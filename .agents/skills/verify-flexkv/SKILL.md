---
name: verify-flexkv
description: Mandatory 3-tier verification harness and evidence-based delivery protocol for FlexKV (and SGLang+FlexKV) changes. Use after implementing or fixing any FlexKV code, before claiming completion or opening an MR.
---

# FlexKV Verification Skill (`pstack`-Inspired Verification Lever)

**"It compiles" is not evidence.** Never claim a FlexKV change works, is fixed, or is ready for MR without running the unified verification lever (`scripts/ci/verify.py`) and citing its generated Evidence Card.

## 1. Single Verification Lever

Always drive verification through `scripts/ci/verify.py` (shared identically by local dev, AI agents, Gongfeng Stream CI, and GitHub Actions):

```bash
# Fast static + contract + pure-CPU C++ gate (~15-45s, zero GPU)
python3 scripts/ci/verify.py --tier 0 --worktree --evidence-out /tmp/flexkv-t0.json

# Full MR CPU gate: Tier 0 + Tier 1 (100+ CPU test files, Hypothesis state machines,
# and on Linux: eventfd/NUMA + 4-rank Gloo distributed contracts) (~45-90s)
python3 scripts/ci/verify.py --tier 0 --tier 1 --worktree \
  --evidence-out /tmp/flexkv-evidence.json \
  --summary-out /tmp/flexkv-summary.md

# Hardware preflight only (auto-pick free GPU, free ports, detect stale .so & zombie procs)
python3 scripts/ci/verify.py --preflight-only

# Tier 2 GPU build + data-plane checksum + 2-layer dummy SGLang+FlexKV E2E smoke
python3 scripts/ci/verify.py --tier 2 --strict-tier2 \
  --evidence-out /tmp/flexkv-t2-evidence.json \
  --summary-out /tmp/flexkv-t2-summary.md
```

## 2. Which Tiers Are Required (See `docs/verification/feature_map.md`)

| Changed Area | Mandatory Tiers |
| :--- | :--- |
| Python control plane (`flexkv/cache/`, `flexkv/prefetch/`, `flexkv/external/`, `flexkv/metrics/`, `flexkv/kvtask.py`) | **Tier 0 + Tier 1** (must be 100% green) |
| SGLang adapter & patches (`flexkv/integration/sglang/**`) | **Tier 0 + Tier 1** (including Linux 4-rank Gloo contract); **Tier 2** (`sglang-e2e`) when changing load/store/layerwise runtime wiring |
| Native C++/CUDA/ROCm & build (`csrc/**`, `setup.py`, `CMakeLists.txt`, `build.sh`, `flexkv/transfer/**`) | **Tier 0 + Tier 1 + Tier 2** (`native_build` + `dataplane` checksum smoke on target CUDA/ROCm host) |
| Tests (`tests/**`) | **Tier 0** (enforces `tests/ci_manifest.json` registration, pytest markers, and zero top-level `sys.modules["flexkv..."]` pollution) + **Tier 1** |

## 3. Self-Healing Loop Protocol (Zero Human Ping-Pong)

1. **Climb in order**: run `--tier 0` first, then `--tier 1`, then `--tier 2`. Never waste GPU time before Tier 0 + Tier 1 are green.
2. **Read structured evidence, not raw logs**: inspect `checks[*].failure_tail` in the generated JSON evidence to diagnose and fix autonomously (up to 5 self-heal iterations before escalating).
3. **Push bugs down the pyramid**: every bug fix MUST add a deterministic regression test (preferring Tier 1 CPU unit or Hypothesis state-machine invariant in `tests/test_state_machine_invariants.py`) and register any new test file in `tests/ci_manifest.json` with a pytest marker.
4. **Never fake a pass**: never skip assertions, never silence `ty`/`ruff`/governance failures, and never claim Tier 2 passed if it reported `skipped`.

## 4. Evidence-Based Delivery Format

When reporting completion to the user or filling an MR description, paste the generated Markdown **FlexKV Verification Evidence Card** (`--summary-out`) verbatim, plus note any skipped platform/GPU tiers explicitly.
