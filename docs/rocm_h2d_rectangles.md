# Opt-in ROCm H2D rectangles

The ROCm classic transfer kernel moves sparse KV rows with GPU compute work.
For jointly contiguous source/destination block runs, this change submits a
pitched H2D rectangle instead, avoiding CPU gather/staging and preserving the
caller's asynchronous stream and existing per-layer completion protocol.

## Enable and fall back

Rebuild the native extension from this branch, then set before worker startup:

```bash
export FLEXKV_USE_CE_TRANSFER_H2D=1
export FLEXKV_ENABLE_CE_MEMCPY2D=1
export FLEXKV_CE_PATH_OPT=1
```

ROCm rectangles remain **off by default**. CUDA's existing default is unchanged.
D2H is unchanged. Unless a diagnostic CE path is explicitly forced, requests
whose layout/segment count is ineligible use the classic transfer kernel.
Disable `FLEXKV_ENABLE_CE_MEMCPY2D` to return to the previous CE policy; disable
`FLEXKV_USE_CE_TRANSFER_H2D` to select the classic H2D backend.

Each rectangle ends within one recorded host-registration chunk. Adjacent host
chunks can have unrelated device mappings, so a host-contiguous run cannot be
submitted across that boundary. Bounds arithmetic stays 64-bit even after
hipify; the explicit large-pool regression covers a pool larger than 2 GiB.
Physical HugeTLB page size and registration chunk size are separate settings.

## Validation and remaining overhead

The exact native change (`933afe496c2b7a5cde9cc20361e0c5cf781db5a5`) was built
and exercised on MI355. The recorded targeted suite passed 35 checks, including
contiguous and fragmented requests, whole/chunked registration, independent
K/V, untouched-byte checks, the >2-GiB pool regression, and configuration tests.
Reproduction requires an allocated ROCm GPU; the large-pool check is opt-in:

```bash
FLEXKV_TEST_LARGE_HOST_POOL=1 python -m pytest -q \
  tests/test_rocm_h2d_rectangles.py tests/test_transfer_backend_config.py \
  tests/test_rocm_backend.py
```

This is the **v4 baseline**, not the later direct-HSA prototype. In a controlled
100Ki-input/95%-hit, CP4TP4, FP8-KV single-P comparison, v4 all-L2 throughput
loss versus paired L1 was 2.26%/2.10% at concurrency 1 and 4.15%/4.40% at
concurrency 4 (start/end baseline deployments). HIP layer callbacks still create
waiting AQL packets; this PR does not remove that remaining dispatch overhead.

The later HSA experiment is reviewed separately. Its combined-optimization
results must not be attributed to this change alone. The tests and short model
runs do not establish long-duration production acceptance or CUDA performance.
