# GDR GPU/CPU transfers

[中文](README.zh-CN.md) · [Mapped backend setup](README-mapped.md)

GDR is optional and **disabled by default**. `RegionBatchGroup` owns its runtime; there is no process-global verbs engine. Configuration is in `flexkv/common/gdr_config.py`, owner registration and leases in `flexkv/transfer/gdr_owner.py`, and native transfer code in `csrc/gdr/`. Transfers use generic `kv_dim` and tensor strides, not model-specific branches.

## Build and install

**Load your deployment's external runtime environment script before building, importing torch or starting serving**, for example `source /path/to/runtime-env.sh`. Device visibility, driver/peer-memory setup and library paths belong to deployment configuration; the repository does not set them.

`FLEXKV_GDR_BACKEND=auto|native|mapped` selects a **build-time** backend:

| Backend | Requirements and registration |
|---|---|
| `native` | NVIDIA CUDA >= 11.3, working GPU peer-memory registration and RDMA write visibility support. Registers the owner's device allocation with SYNC_MEMOPS. |
| `mapped` | `FLEXKV_ENABLE_KERNEL_TRANSFER=0` and a compatible runtime exposing a verbs-registerable `hostPointer` peer mapping. This is not a host staging buffer. |
| `auto` | Selects `native` when kernel transfer is enabled, otherwise `mapped`; it does not detect installed runtime packages. |

For native builds, install the project's Python/build dependencies, a CUDA toolchain, CMake, liburing and rdma-core development headers/libraries (such as `libibverbs-dev`). GPU peer-memory support (such as `nvidia-peermem`) and sufficient memlock must be available. From the repository root:

```bash
source /path/to/runtime-env.sh
git submodule update --init --recursive
# setup.py consumes build/include and build/lib.
cmake -S . -B build -DFLEXKV_ENABLE_MONITORING=OFF
cmake --build build -j
FLEXKV_ENABLE_METRICS=0 FLEXKV_ENABLE_GDR=1 \
FLEXKV_ENABLE_KERNEL_TRANSFER=1 FLEXKV_GDR_BACKEND=native \
python -m pip install -v --no-build-isolation -e .
python -c 'from flexkv import c_ext; print(c_ext.__file__); print("GDR compiled:", c_ext.gdr_compiled())'
```

See the [mapped guide](README-mapped.md) for host-only installation. Without `FLEXKV_ENABLE_GDR=1`, the extension does not link libibverbs. A compiled extension does not enable GDR by itself, and `gdr_compiled()` is not a hardware correctness check.

## Runtime configuration

Use [the SGLang YAML example](../../examples/sglang_adaption/flexkv_mapped_gdr.yml) as a reference, adjusting cache capacity and backend settings for your deployment. The example forces both directions to `path: gdr` but allows initialization fallback to CE; the **parser defaults** are `enabled: false`, `path: auto`, `selector: avgbytes` and `on_init_failure: original`.

H2D and D2H are configured independently:

| Direction `path` | Behavior |
|---|---|
| `original` | Preserve the existing `use_ce_transfer_*` decision and CE subpath logic. |
| `ce` | Select the existing CE backend, including its gather/segment logic. |
| `kernel` | Select the existing SM copy kernel; unavailable in host-only builds. |
| `gdr` | Force GDR selection, bypassing performance thresholds, but still honor the initialization-failure policy. |
| `auto` | Use this direction's selector; otherwise choose `original`. |

For `auto`, `avgbytes` requires average contiguous-segment bytes **strictly below** `gdr_when_ce_avg_bytes_below` (default 524288) and block-fragment bytes **at most** `gdr_max_block_fragment_bytes` (default 131072). `segments` instead requires at least `segment_threshold` (default 8) segments and the same fragment bound. These are heuristics, not universal bandwidth crossover points or instructions to wait for more data.

Other settings:

- `use_dedicated_gdr_thread` defaults to **false** in both Python and C++. Enabling it adds a persistent execution thread per local GPU; it does not guarantee a speedup.
- `qp_count` defaults to 4, allowed range 1–16. `d2h.read_depth` defaults to 16; accepted values are 0 or powers of two up to 128. Zero requests the largest supported power of two, capped at 128.
- `nic_names: []` selects active NICs by PCI topology. An explicit list uses the process-visible logical GPU order; GPU and NIC indices are not interchangeable.
- H2D requests are **not coalesced** and retain layerwise counters. `d2h.batch_requests` defaults to 1 (disabled), with range 1–64; `d2h.max_batch_blocks` defaults to 8192. Coalescing only combines already-received requests, never sleeps to fill a batch, never splits a request, and respects pool and destination-overlap boundaries. Original operation IDs/results remain distinct. Coalescing may precede an `auto` decision that chooses the original backend.
- `diagnostics.summary`, `timing` and `probe` default to false. Enable them only for separate diagnostic runs; use `FLEXKV_LOG_LEVEL=INFO` to see INFO diagnostics.

### Shared-KV D2H and layerwise H2D

`d2h.auto_layer_parallel: true` is the default. For eligible shared-KV requests with default sharded ownership, automatic D2H layer partitioning requires every rank's direct endpoint to be usable, equal per-rank chunk sizes and the complete unsharded chunk to select GDR. Explicit CE/kernel requests, H2D, nonshared KV and unavailable ranks keep their original ownership. The full-chunk check prevents mixed byte/layer ownership after fallback.

Set `d2h.auto_layer_parallel: false` to retain caller ownership. Explicitly setting `FLEXKV_KV_SHARED_ACROSS_RANKS_MODE` also disables the automatic override; `layer_parallel` applies to identical KV replicas, not head-sharded KV. This is independent of `FLEXKV_ENABLE_LAYERWISE_TRANSFER=1`, which controls layerwise H2D GET and must be set before starting Python/SGLang, not as a YAML substitute.

## Ownership, visibility and errors

The allocation owner registers the **original KV storage** and exports address/rkey metadata through existing tensor handles. Workers establish their own sender QPs against owner target QPs and translate imported addresses to owner addresses. They **never register imported CUDA IPC aliases**. H2D WRITEs land in final KV; D2H READs source final KV. There is no GPU payload staging, gather/scatter kernel or extra GPU-local payload copy. NIC traffic still consumes PCIe/HBM bandwidth.

The owner handshake validates GPU PCI identity, NIC, port, GID, MTU and READ depth. Tensors remain alive while registered. Workers drain and destroy sender resources before closing leases or releasing imported mappings/host registrations. GPU suspend waits for the worker barrier, closes owner MRs, then releases exported VMM handles; resume creates fresh endpoints and mappings. Live MR-backed allocations are not automatically evicted.

The caller must preserve three ordering boundaries:

1. **H2D write-after-read:** destination blocks must be free of readers before submission. A worker-local stream event cannot order another process's compute or hold back the NIC. Allocation lifetime and the caller's synchronized block-reuse protocol must provide this ordering.
2. **D2H read-after-write:** writing kernels must already have been submitted, and source blocks, buffers and IDs must remain valid until completion. Before eligible D2H work, the worker requests a producer fence in the original allocation process, not its own CUDA context. Received-batch fences are reused only for operations received before the fence began; a later arrival requires a fresh fence, and a coalesced request uses its latest child's arrival time. Failed exchanges poison subsequent transfers rather than accepting stale ACKs. This conservative owner-wide synchronization has an end-to-end cost.
3. **H2D visibility before notification:** layer-ready is published only after completion and the backend's visibility boundary. D2H reports host data ready only after its READs complete.

Native GDR uses SYNC_MEMOPS and CUDA's RDMA write-ordering/flush support. Mapped GDR performs a small read-back on each QP that issued WRITEs in the epoch, waits for completion, then calls the compatibility runtime's `cudaDeviceSynchronize` before layer notification. A WRITE CQE or worker-context synchronization alone is not a cross-process visibility guarantee. Do not remove these steps without deployment-specific cross-process hardware validation. **Do not set `FLEXKV_GDR_SKIP_FLUSH` when serving**; it disables a visibility step and cannot produce a correctness acceptance result.

`on_init_failure: original` allows fallback for missing owner metadata or failed endpoint/owner registration; `error` fails an operation selecting GDR. Use `error` in strict hardware comparisons so fallback cannot masquerade as GDR. There is **no staging fallback**. New host-region registration errors fail the operation. Once posting starts, partial post failures, CQ errors/timeouts or visibility failures leave completion uncertain and terminate the worker rather than allow reuse of potentially live buffers. Ordinary preflight errors drain previously posted chunks before reporting failure.

GDR covers uncompressed GPU/CPU region-batch transfers. Other storage routes retain independent workers and registrations: Mooncake CPU/REMOTE, SSD, GDS and NIXL do not share GDR's PD/CQ/QP/MR resources. Coexistence is not a hardware resource-capacity guarantee. Existing restrictions still apply, including GDS requiring SSD, NIXL requiring GDS and effective TP=1, and GDS excluding KV sharing. Host-only builds do not support GDS/nvcomp. REMOTE prefetch must reach CPU before H2D, and writeback reaches REMOTE after D2H completes.

## CPU contracts and hardware validation

The retained regression entry points are:

```bash
# From the repository root. Requires Python and a C++17 compiler.
python tests/gdr/test_contracts.py
# Requires pytest; bypass the hardware-oriented parent conftest.
python -m pytest -q --noconftest tests/test_rebase_gdr_config.py
```

`test_contracts.py` compiles `tests/gdr/native_contract.cpp` against the necessary fake CUDA/verbs headers for native and mapped variants. It checks a small CPU contract: inline/default-false and explicit dedicated execution, synchronous `run_batch` completion/error propagation and draining, H2D/D2H round trips, initialization fallback/error, and mapped address aliases. The Python configuration/worker contracts use a mocked native extension. The direct script avoids hardware-oriented pytest collection; pytest collection of the C++ contracts is opt-in via `FLEXKV_RUN_GDR_TESTS=1`.

**These are fake CUDA/verbs CPU contracts, not GPU/NIC integration tests.** They do not establish physical RDMA visibility, real CUDA IPC correctness, concurrent-backend compatibility or performance. Hardware smoke tests, visibility experiments and performance launchers are outside this minimal test suite. The commands above are usage instructions, not a statement that validation has passed.

Before deployment, separately validate real owner/worker processes, both transfer directions, consuming kernels immediately after layer-ready, safe block reuse, lease teardown and a fresh owner generation. Same-process payload checks or eventual readback after extra synchronization do not establish the cross-process visibility boundary.

For performance, compare matched configurations in repeated **ABABAB** order (A = baseline, B = GDR), controlling model/TP, layouts, block fragmentation, cache/warmup state, thread limits, NIC placement and background load. Report latency/throughput distributions and run-to-run variation, not a single warm-serving req/s sample. A one-off difference is insufficient to claim a gain, regression or “within noise.” Keep diagnostic logging outside headline measurements; transfer-only throughput does not establish serving benefit.

## Troubleshooting

- **Initialization or registration failure:** inspect the actual loaded extension, peer-memory support, memlock, RDMA libraries and driver compatibility. NIC port 1 must be active; Ethernet requires a nonzero RoCE GID with known v1/v2 type. Failed QP candidates are destroyed before retry, and workers must use the endpoint selected by the owner.
- **Ambiguous topology:** automatic selection compares canonical PCI paths and fails on missing paths or equal-best NICs rather than guessing. Inspect `[GDR-NIC]` at INFO level and set `gdr.nic_names` explicitly if needed.
- **Wrong or stale data:** check caller block lifetime, owner producer ordering and visibility steps first. Do not hide failures by enabling fallback, adding consumer synchronization to a visibility check or disabling flush.
- **Layerwise timeout:** use a notification mode supported by the runtime; mapped/host-only deployments should prefer `polling` when `cudaLaunchHostFunc` is unavailable. Inspect worker errors and eventfd write failures; increasing `FLEXKV_LAYERWISE_WAIT_TIMEOUT_S` (default 240 seconds) does not repair missing notifications.
- **Unexpected latency:** inspect CPU oversubscription and owner-wide fence cost. `OMP_NUM_THREADS`/`MKL_NUM_THREADS` constrain CPU library pools, not FlexKV's C++ transfer threads. Keep pool settings consistent across comparisons and measure before enabling the dedicated GDR thread.
