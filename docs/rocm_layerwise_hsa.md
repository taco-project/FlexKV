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
tensors whose block pitch equals copy width. The worker must be L2-only, without
SSD or SWA sidecars, and its number of GPUs must equal the eventfd TP group size.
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

Engineering validation results and performance measurements will be recorded
in the PR after the final source has passed the MI355 checks. Historical prototype
results must not be presented as measurements of this implementation.
