# ROCm layerwise HSA backend

This opt-in backend restores registered host KV into layer-sharded GPU KV using
ROCr rectangular SDMA copies. CPU acquire waits observe each layer's completion
before writing its existing eventfds. Later layers can still be copying while
the model computes earlier layers. No HIP host callback or AQL completion-wait
packet is inserted by this backend.

The historical proof of concept lives in `experiments/rocm_layerwise_hsa/`.
Its installer and benchmark numbers are not the native backend's validation.
The normal package now contains the backend; do not install the experiment hook.

## Build and enable

Build the normal FlexKV package against ROCm (`bash build.sh --rocm --release`).
Only the ROCm build compiles `layerwise_hsa.cpp` and links `hsa-runtime64`.
CUDA builds have no HSA library requirement and retain their existing behavior.

```bash
export FLEXKV_USE_CE_TRANSFER_H2D=1
export FLEXKV_ENABLE_CE_MEMCPY2D=1
export FLEXKV_CE_PATH_OPT=1
export FLEXKV_LAYERWISE_NOTIFY_MODE=hostfunc
export FLEXKV_ROCM_LAYERWISE_HSA=1
# Optional operation deadline, default 30000 ms:
export FLEXKV_ROCM_HSA_TIMEOUT_MS=30000
```

Restart workers after changing these options. The default is disabled. The
`hostfunc` setting ensures an ordinary HIP fallback drains before the next
operation; the HSA path itself uses CPU signal waits, not host callbacks.
The service's existing layer-eventfd protocol and block ownership remain intact.
Disabling the opt-in and restarting restores the ordinary HIP path.

## Supported scope and fallback

The initial support scope is multi-group, single-head combined KV (`kv_dim=1`),
`layer_sharded`, with exactly one GPU owner per local layer and contiguous GPU
tensors whose block pitch equals copy width. Validation covers L2-only deployments
with L3 disabled. The worker rejects SSD/SWA sidecars, and its number of GPUs must
equal the eventfd TP group size. The worker does not identify every upstream L3
configuration; L3 end-to-end use is outside this validation scope.
Host registration may use one region or multiple chunks, including HugeTLB
backing; each rectangle is split at the actual registration boundary. Logical
rank is mapped to the GPU's HSA agent by PCI domain and BDF, not ordinal guessing.

Unsupported layouts and excessive joint source/destination fragmentation use
the ordinary HIP path **before submission**. Negative/out-of-range block IDs,
duplicate destinations, invalid counter IDs and integer overflow are errors;
they do not fall through to unchecked copying. Once a copy is accepted by HSA,
the operation never retries through HIP. Look for `backend=hsa_layerwise` or
`backend=hip_layerwise fallback=...` in transfer logs; setting an environment
variable alone does not prove backend coverage.

## Ownership, failure, cancellation and shutdown

The Python backend holds the CPU tensor and every imported GPU IPC tensor.
Native signals are pooled and reused only after the previous operation drains.
Submission uses resident rank threads. Each operation has its own readiness
timestamps, cancellation/error state and eventfd counter. A failed submission
stops further submission and layer publication, then drains every accepted copy
before raising the existing worker error. The next operation starts clean;
there is no process-wide circuit breaker or manual reset requirement.

A completion signal of zero means success; a negative value means a completed
copy error. This follows the [ROCr async-copy contract](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/docs-7.0.1/api-reference/api.html).
Only successful acquire completion permits layer notification. Notification
failures also drain before returning; eventfds must be nonblocking.

`cancel_current()` cooperatively cancels the active operation; idle cancellation
does not affect the next request. `close()` prevents new operations, cancels the
active operation and waits for its accepted DMA. Worker shutdown calls it before
host unregister. These APIs do not introduce a new scheduler cancellation
protocol; ordinary worker shutdown still uses the existing manager protocol.

**A deadline is not permission to free memory.** At the deadline, new submissions
and notifications stop. Accepted copies are retained until signals become
terminal, then this operation fails. If a GPU/driver never completes a signal,
the backend logs the retained ownership and waits with CPU backoff. It does not
return a false drained status or reuse those blocks. The existing worker process
supervisor's terminate/kill escalation remains the hard-fault boundary. This
change does not claim transparent request-local recovery from a hung GPU or
device reset; that requires a separate process/device recovery protocol.

## Reproducible checks

CPU-only checks, including the same C++ operation state machine used in the
backend (C++17 compiler required):

```bash
python -m pytest --noconftest -q tests/test_hsa_layerwise_plan.py tests/test_hsa_layerwise_state.py
```

On a built ROCm package and assigned GPUs:

```bash
python -m pytest -q tests/test_hsa_layerwise_rocm.py tests/test_rocm_h2d_rectangles.py \
  tests/test_transfer_backend_config.py tests/test_rocm_backend.py \
  tests/test_layerwise_eventfd_timing.py tests/test_layerwise_swa_eventfd_contract.py
```

The HSA GPU tests cover one/four ranks, two KV groups, whole/chunked registrations,
changing source bytes, repeated signal reuse, two independent counters,
per-layer visibility, untouched blocks, input rejection, fallback and shutdown.
CPU fault injection covers rejected submissions, negative signals, pending
signals after deadline, cancellation, dispatch/notification errors, and healthy
work after a failed operation. Mock faults are not physical GPU-reset tests.

## Native implementation validation

Measured source: `09052b9ce3408bc796ec05980a345324019d82d9`. The
[machine-readable record](rocm_layerwise_hsa_validation.json) contains source and
binary hashes, workload, exact measurements and evidence-archive SHA-256.
Later documentation-only commits do not change the measured implementation.

- MI355 / ROCm 7.2: 64 focused tests passed, including the real GPU tests and
  nine CPU fault scenarios above. Four historical installer checks also pass.
- The unchanged four-process realistic checker restored 4,640,256,000 bytes per
  operation across 78 original layers with main/index KV, 1-GiB physical HugeTLB
  and three counters. It checked every byte immediately after each layer eventfd.
  Ordinary and split main/index ownership passed 16 native restores; fragmented
  fallback passed eight HIP restores, including untouched-block checks.
- End-to-end HY4: 102400 input / 97280 cached / 5120 new / one output token,
  CP4TP4, FP8 KV, 256-GiB L2, L3 disabled and six hardware queues. Both HIP and
  HSA included the same CPU prefix optimization. Identical inputs, alternating
  AB/BA, matched preparation waits and fixed CPU affinities were retained.

Loss is `100 * (1 - L2 throughput / paired L1 throughput)`; positive is slower.
Each throughput counts only new tokens. Intervals use paired bootstrap and do
not account for systematic bias.

| Campaign / backend | Concurrency | L2 share of cached tokens | Loss | 95% interval | Pairs |
|---|---:|---:|---:|---|---:|
| Main / HIP control | 4 | 100% | +3.783% | [+3.544%, +4.011%] | 6 |
| Main / native HSA | 1 | 100% | +0.601% | [-0.381%, +1.741%] | 6 |
| Main / native HSA | 4 | 25% | +0.186% | [-0.876%, +1.140%] | 6 |
| Main / native HSA | 4 | 50% | -0.055% | [-1.795%, +1.335%] | 6 |
| Main / native HSA | 4 | 75% | -0.957% | [-1.670%, -0.257%] | 6 |
| Main / native HSA | 4 | 100% | +0.001% | [-0.359%, +0.442%] | 6 |
| Main / L1 vs L1 control | 4 | 0% | -1.245% | [-2.294%, -0.195%] | 4 |
| Supplement / L1 vs L1 control | 4 | 0% | -0.054% | [-0.412%, +0.264%] | 12 |
| Supplement / native HSA | 4 | 100% | +0.283% | [-0.439%, +1.041%] | 12 |

The initial L1-only control also differed by -1.24%; the negative 75%-L2 result
is therefore not asserted as a stable benefit. The additional controls were
planned after observing this bias, in the same native deployment. Main and
supplemental results remain separate; no slow rounds were removed or replaced.
The larger all-L2 repeat supports substantially reduced loss, not strict zero
loss or an equivalence guarantee below 1%.

All 476 formal performance requests completed; 132 warmup requests are excluded.
All 64 paired batch shapes match (C4: one then three sequences). All 150 formal
native restores have verified backend logs with the exact byte count and 78
layer notifications. Three synthetic input cases also produced identical eight
output token IDs in L1, L2 and repeated-L1 arms (nine separate probe requests).
This does not prove full-logit equivalence or general generation correctness.

The host was shared. No foreign processes were observed on the four assigned
GPUs in 1222 ownership samples, but sampling cannot exclude all shared-resource
interference. Full-capacity, high-concurrency, long-duration, other-GPU and
physical GPU-fault acceptance remain outside these checks. The service's six
original files were restored with matching hashes and a successful health check.
