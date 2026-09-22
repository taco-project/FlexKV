# Historical ROCm layerwise HSA prototype

For the integrated backend, use [the native backend guide](../../docs/rocm_layerwise_hsa.md).
This directory preserves the original measured source and provenance. Do not
apply its monkey-patch installer to the integrated backend.

**Draft research backend, disabled by default; not a production replacement.**
This packages the direct-HSA prototype measured on MI355 without silently
rewriting the implementation. `hsa_layerwise.cpp` is byte-identical to the tested
source. The Python implementation only changes the shared-library lookup to a
sibling file. `provenance.json` records both source and packaged SHA-256 values.
The reversible installer and its three CPU tests are new packaging work.

## Problem and mechanism

The v4 HIP rectangle path retains host callbacks for layer completion. In the
representative 4.64-GB restore, tracing observed 792 AQL barriers and 396 host
callbacks. A separate zero-byte experiment reproduced about 36% GEMM-envelope
slowdown using unsignalled barriers, including with no cache fence. Workgroup
entry spread increased from about 0.36 to 30 microseconds while the arithmetic
body changed less than 0.4%. This supports dispatch interference rather than
requiring transfer-bandwidth contention. It does not identify a firmware
arbitration rule or prove every model kernel has the same cause.

The prototype submits `hsa_amd_memory_async_copy_rect`, waits for each layer's
completion signals with CPU acquire semantics, then writes the existing eventfds.
Later layers can continue copying while the model consumes completed layers.
Accepted copies are drained before returning after a submission rejection;
there is no whole-request GPU synchronization replacing layerwise overlap.

The guards require ROCm, multi-group layer-sharded cache, one KV head/dimension,
no SWA/SSD, an eligible contiguous layout, and recorded host registration. Too
many source/destination segments and other ineligible operations use v4. Logs
distinguish HSA from v4 fallback; performance claims require auditing coverage.
The agent mapping is the measured single-PCI-domain BDF mapping, not a general
multi-domain/multi-node implementation.

## Build and explicitly install for an allocated experiment

Requires Linux/ROCm, the native v4 extension from the base PR, and the exact v4
`flexkv/transfer/layerwise.py` (SHA-256 checked by the installer). Stop only your
allocated experiment's workers before installing or restoring. No binaries are
committed. This is deliberately outside the normal wheel/build/import path.

```bash
bash experiments/rocm_layerwise_hsa/build.sh
python experiments/rocm_layerwise_hsa/test_install.py
python experiments/rocm_layerwise_hsa/install.py install \
  --target /path/to/installed/flexkv/transfer/layerwise.py \
  --backup-dir /path/to/new-experiment-backup
```

Before restarting the experiment, set:

```bash
export FLEXKV_USE_CE_TRANSFER_H2D=1
export FLEXKV_ENABLE_CE_MEMCPY2D=1
export FLEXKV_CE_PATH_OPT=1
export TASK_HSA_LAYERWISE=1
export TASK_HSA_ACTUAL=1
export TASK_HSA_LAYERWISE_LOG=/path/to/experiment-operations.jsonl
```

The directory containing the Python module/library must be available at the
same absolute path in every worker. `TASK_HSA_ACTUAL=0` keeps the logging hook but
selects v4. Unset both TASK switches for normal startup. After stopping workers,
restore the exact backed-up file with:

```bash
python experiments/rocm_layerwise_hsa/install.py restore \
  --target /path/to/installed/flexkv/transfer/layerwise.py \
  --backup-dir /path/to/new-experiment-backup
```

The installer refuses an unknown baseline or overwrite of later source edits.
It neither starts services nor allocates hugepages or changes GPU queue settings.

The controlled runs also fixed CPU placement for **every** variant. With an
external, topology-correct CPU/NUMA launcher, the experiment used
`SGLANG_SET_CPU_AFFINITY=0`, `SGLANG_AUTO_NUMA_BIND=0`,
`HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0`, `PYTHONHASHSEED=0` and
`GPU_MAX_HW_QUEUES=6`. These are experiment conditions, not new library defaults.
Verify actual thread masks, not just the parent's launch command. Physical
1-GiB HugeTLB and 1-GiB registration chunks were separately verified; do not
reserve host pages or copy CPU/node numbers without checking resource ownership.
Queue counts 4/6/8 did not show a stable monotonic model benefit.

## Measured evidence

100Ki input, 97,280 cached tokens, 5,120 new tokens, one output token; CP4TP4,
FP8 KV, MoE2 reduction, MTP 1/2, L3 off, 256-GiB L2 with physical 1-GiB pages,
1-GiB registration chunks and six HIP hardware queues. Each comparison used
12 input-matched AB/BA pairs and matched batch shapes. Positive loss means slower
than paired L1; figures are throughput loss, not isolated copy time.

| Controlled configuration | C1 all-L2 loss | C4 all-L2 loss |
| --- | ---: | ---: |
| v4, initial baseline | 2.26% | 4.15% |
| CPU prefix only | 1.63% | 3.99% |
| HSA only | 1.53% | 0.68% |
| HSA + CPU prefix | 1.12% | 0.53% |
| v4, final baseline | 2.10% | 4.40% |

C4 HSA-only loss reduction versus the two v4 baselines is 3.47/3.71 percentage
points, with paired 95% intervals [3.00,3.92]/[3.42,4.01]. The CPU-only or extra
CPU-on-HSA E2E improvement intervals cross zero. This PR contains no SGLang CPU
patch. In a separate aligned full-optimization ratio matrix, all-L2 loss was
C1 0.93% [0.49,1.33], C4 0.43% [0.20,0.64]. Do not splice absolute throughput
between these different corpora or call either result zero loss.

The prior small-case checks verified exact bytes, untouched sentinels, layer
visibility, counter slots, fragmented fallback and one mid-submission rejection
followed by recovery. The latest ratio matrix had 528 formal requests and 240
formal HSA restores, all on HSA with 78 ordered layer completions. These historical
GPU results validate the recorded prototype, not newly packaged installation
against a model. Current packaging checks and a rebuild are reported separately.
At PR preparation, three installer CPU checks passed and the exact C++ library
rebuilt with hipcc on gfx950; two existing unchecked `hipSetDevice(saved)` return
sites emit warnings. No model service was restarted for packaging. An earlier
eight-output-token probe differed both across L1/L2 and across repeated L1 runs;
its cause remains unresolved, so byte correctness is not full model equivalence.

## Before promotion out of draft

- Integrate a backend through supported worker interfaces instead of monkey
  patching private tables; gate topology/layout/PCI-domain support explicitly.
- Implement and validate GPU/device-fault and completion-signal error handling.
  The current wait loop accepts values below one and has no bounded cancellation
  or GPU-reset recovery. A rejected submission test does not cover GPU faults.
  Do not introduce a timeout that releases storage still referenced by SDMA.
- Validate abort, reset, concurrent shutdown, request-local failure isolation and
  long-duration resource ownership. The current prototype creates CPU submission
  threads per operation and constructs descriptors in Python.
- Check complete model-output equivalence, full capacity, high fragmentation,
  high concurrency and real request arrivals. A previous C35 all-L2 point fell
  back to v4 and cannot validate HSA performance at C35.
- Validate other AMD generations/ROCm releases separately. HSA and this AQL
  mechanism are AMD-specific; CUDA requires a separately designed backend and
  fresh evidence, not merely renaming APIs.

Primary API references: [AMD HSA API](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/doxygen/html/hsa__ext__amd_8h.html),
[ROCm marker/callback implementation](https://github.com/ROCm/clr/blob/rocm-7.2.4/rocclr/device/rocm/rocvirtual.cpp).
