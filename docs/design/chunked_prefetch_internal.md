# Chunked prefetch: internal integration

This port carries the prefetch delta from public FlexKV #291 (`fb7cc97`)
onto FlexKV-internal `edf5f1c`. The design and configuration remain as described
in [the reference](chunked_prefetch_reference.md). Its historical public
GPU/performance results do not validate this internal combination.

## Preserved internal behavior

- `wait_complete` uses whole-task prefetch and does not start chunk control
  threads. `timeout` and `best_effort` use the opt-in session runtime.
- Namespace is passed through both the legacy and chunked connector APIs.
- Existing cancellation/drain ownership, busy-reset rejection, bounded
  Mooncake transfers, replica IDs, and the integer SWA sidecar policy remain.
- SGLang's existing restore admission and fallback compute budget remain;
  L3 accounting intersects the published span with the actual restored prefix.
- `FLEXKV_MAX_INFLIGHT_PREFETCHES` continues to govern legacy task admission.
  Chunked sessions use `prefetch_max_sessions` and `max_inflight_chunks`.

## Companion SGLang port

Use `sglang_chunked_prefetch_internal.patch` in `flexkv/integration/sglang/`
against the SGLang-internal cache stack at `65eb0f8e4a`, or the consolidated
AMD cache branch at `a32860e5ad`. The patch was checked against both trees.
It targets the internal ordinary RadixCache adapter and its request layout;
it does not import the newer public SGLang hybrid cache class.

The adjacent `sglang_chunked_prefetch.patch` remains the public integration
patch. Apply only the patch appropriate to the SGLang repository/base in use.

Public FlexKV #266 is not included. It removes ready-prefix fields used by
the planner and requires a coordinated planner/test migration before adoption.

## Validation on 2026-09-15

- FlexKV: 509 passed, 9 skipped across 27 targeted test files, with the real
  ROCm native extension and both Python/C++ radix implementations. The same
  suite passed again after compiling all five prefetch modules with Cython
  3.3.0 and the release compiler directives. New negative-index accesses were
  removed because release builds disable wraparound.
- Both SGLang bases: 157 passed and 12 subtests passed per base across six
  test files, including queue admission, namespace, restore ownership,
  partial-restore compute budgets, L3 span accounting, and PrefillAdder.
  Test files ran in separate processes to isolate existing global mocks.
- Changed Python sources matched the tested container copies by SHA-256.
  Ruff, SGLang import ordering/CPU-test registration, and patch checks passed.
- Containers had no GPU devices or network access. Python was 3.12; the
  FlexKV native build used Torch 2.10/ROCm 7.2.4. This validates control-plane,
  CPU bytes, native radix, IPC, and compiled prefetch behavior, not GPU/RDMA,
  multi-rank output correctness, performance, or a complete release wheel.

The attempted CUDA native build hit pre-existing undefined identifiers
`chunk_size_in_int64` and `ce_trace_log` in `csrc/transfer.cu`. This port leaves
that source and the rest of the native data plane unchanged; the native suite
above used the successful ROCm build. An initial Cython 0.29.37 probe also failed
against Python 3.12 tracing headers; the compiled-module result uses 3.3.0.
