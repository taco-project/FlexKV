# FlexKV Verification Feature Map

This document maps every FlexKV subsystem to its verification tiers, invariants, and exact commands executed by `scripts/ci/verify.py`.

## Verification Hierarchy (Inverted Pyramid)

1. **Architecture & API Boundaries** — enforce invariants structurally (e.g., single `MooncakeDistributedStore` per process, paired lock/unlock handles, explicit tier manifest).
2. **Tier 0: Deterministic Static, Contract & Pure-CPU C++ Gates (~15–45s, `block-mr: true`)**
   - `scripts/ci/check-python.sh`: baseline-diff `ty` + baseline-diff `ruff` (zero new errors without breaking on historical debt).
   - `scripts/ci/check-integration-contracts.py`: `FlexKVConnector` public API surface, `sglang_*.patch` diff integrity & symbol drift, observability exports.
   - `scripts/ci/check-test-governance.py`: 1:1 `tests/ci_manifest.json` completeness, mandatory pytest markers on new/changed tests, ban on unguarded top-level `sys.modules["flexkv..."]` mutations.
   - `scripts/ci/check-cpp-cpu.sh`: CMake `xxhash` + `flexkv_logging` + `ctest` (or direct C++17 compile/run of `tests/cpp/test_layerwise_hsa_state.cpp` — 9 HSA concurrency & drain scenarios).
3. **Tier 1: CPU Control-Plane, Distributed Protocol & State-Machine Invariants (~35–90s, `block-mr: true`)**
   - `tests/flexkv_cpu_test_support.py`: cross-platform (Linux + macOS) opt-in CPU control-plane shim that keeps native/GPU gates honest.
   - `tier1_cpu` (99 files, single pytest process) + `tier1_cpu_isolated` (2 files): full control-plane unit suite covering CacheEngine, RadixTree/SWA, Mempool/NUMA, Prefetch, L2 runtime, Mooncake fault/budget/single-client/HA, SGLang connector/store/lookup/layer-split, and Prometheus observability.
   - `tests/test_state_machine_invariants.py`: deterministic Hypothesis `RuleBasedStateMachine` & property suites verifying RadixTree+SWA `I0–I4` + zero leak/double-free, NUMA Mempool conservation, and Mooncake bounded-GET / fault-injection contracts.
   - `tier1_cpu_linux` (7 files) + `tests/run_sglang_batched_mapping_distributed.py`: Linux `eventfd`, `sched_getaffinity`, HA worker respawn, and 4-rank real Gloo distributed `batch_restore` contract (14 positive/negative cross-rank fault cases).
4. **Tier 2: Dual-Arch Native Build, Preflight & Lightweight GPU/SGLang E2E Smoke (~2–10m)**
   - `scripts/ci/preflight.py`: auto-detects CUDA/ROCm GPUs, selects free card(s), allocates conflict-free TCP ports, checks `c_ext` staleness, flags stale `sglang`/`flexkv` processes.
   - `scripts/ci/check-native-build.sh`: real CUDA or `--rocm` CE-only extension build + `flexkv.c_ext` symbol import check.
   - `scripts/ci/smoke_sglang_flexkv.py`: synthetic GPU↔CPU MLA/GQA bit-exact checksum roundtrip + native core pytest + 2-layer `--load-format dummy` SGLang+FlexKV E2E smoke asserting non-zero offload/hit and zero fatal logs.

## Subsystem-to-Tier Matrix

| Subsystem | Paths | Tier 0 | Tier 1 (CPU) | Tier 2 (GPU/Build) |
| :--- | :--- | :---: | :---: | :---: |
| RadixTree & Node-Mounted SWA | `flexkv/cache/radixtree.py`, `swa_cache_engine.py` | `ty`/`ruff` | `test_swa_*`, `RadixTreeSWAStateMachine` | `CRadixTreeIndex` native parity |
| Mempool & NUMA Allocation | `flexkv/cache/mempool.py`, `flexkv/common/numa.py` | `ty`/`ruff` | `MempoolNumaStateMachine`, `test_numa_spread.py` (Linux) | `test_numa_mempool.py`, hugepage |
| Mooncake L3 & HA Mitigation | `flexkv/external/*`, `flexkv/transfer/worker.py` | `ty`/`ruff`, observability | `test_mooncake_*`, `test_l3_*`, `test_ha_l3_*`, bounded-GET props | Live Mooncake + fault injection |
| Prefetch & L2 Runtime | `flexkv/prefetch/*`, `flexkv/kvtask.py` | `ty`/`ruff` | `tests/prefetch/*`, `tests/l2_runtime/*` | Native planner & GPU prefetch |
| SGLang Connector & Patches | `flexkv/integration/sglang/**` | Connector + patch symbol check | `test_sglang_*`, 4-rank Gloo `batch_restore` (Linux) | 2-layer dummy SGLang+FlexKV E2E |
| C++ / CUDA / ROCm Data Plane | `csrc/**`, `CMakeLists.txt`, `setup.py`, `build.sh` | `check-cpp-cpu.sh` (9 HSA C++ cases) | Control-plane contract suite | `check-native-build.sh` (CUDA & ROCm) + MLA/GQA bit-exact smoke |
