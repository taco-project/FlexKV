#!/usr/bin/env python3
"""Unified 3-tier verification lever for FlexKV (shared by CI, local dev, and AI agents).

Inspired by Lauren Tan (@poteto) / pstack verification hierarchy:
  - Tier 0 (~15-45s, CPU): ty + ruff baseline-diff, SGLang/observability static contracts,
    test-manifest governance gate, pure-CPU C++ compilation & HSA state-machine C++ tests.
  - Tier 1 (~35-90s, CPU): cross-platform CPU control-plane unit suite (100+ test files),
    isolated global-state tests, Hypothesis property-based state-machine invariants, and
    (on Linux) eventfd/NUMA + 4-rank real Gloo distributed batch_restore contracts.
  - Tier 2 (~2-10m, GPU/Toolchain): preflight free-GPU/port selector, real CUDA/ROCm native
    c_ext build check, synthetic GPU<->CPU MLA/GQA bit-exact checksum smoke, and 2-layer
    dummy-weight SGLang+FlexKV E2E smoke with hard metric assertions.

Always emits structured JSON evidence (--evidence-out) and a compact Markdown MR summary
(--summary-out) so both humans and coding agents inspect objective proof instead of raw logs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
MANIFEST_PATH = REPO_ROOT / "tests/ci_manifest.json"
sys.path.insert(0, str(SCRIPT_DIR))

from preflight import run_preflight  # noqa: E402


def _git_output(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except subprocess.CalledProcessError:
        return "unknown"


def _resolve_default_base() -> str:
    for ref in ("origin/master", "master", "HEAD~1"):
        rc = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc == 0:
            return ref
    return "HEAD"


def _tail(text: str, max_lines: int = 35) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-max_lines:])


def _parse_pytest_counts(output: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for line in reversed(output.splitlines()):
        if any(tok in line for tok in (" passed", " failed", " skipped", " error")):
            for key in ("passed", "failed", "skipped", "error", "errors", "warnings", "subtests passed"):
                m = re.search(rf"(\d+)\s+{re.escape(key)}\b", line)
                if m:
                    counts[key.replace(" ", "_")] = int(m.group(1))
            if counts:
                break
    return counts


def _effective_cpu_count() -> int:
    """Return container cgroup-aware CPU count (avoids oversubscribing shared CI containers)."""
    host_cpus = os.cpu_count() or 2
    # cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
    try:
        raw = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip().split()
        if len(raw) == 2 and raw[0] != "max":
            quota, period = int(raw[0]), int(raw[1])
            if quota > 0 and period > 0:
                return max(1, min(host_cpus, quota // period or 1))
    except OSError:
        pass
    # cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    try:
        quota = int(pathlib.Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
        period = int(pathlib.Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="utf-8").strip())
        if quota > 0 and period > 0:
            return max(1, min(host_cpus, quota // period or 1))
    except OSError:
        pass
    return host_cpus


def _run_step(
    name: str,
    tier: int,
    cmd: List[str],
    *,
    env: Optional[Dict[str, str]] = None,
    timeout: int = 600,
    parse_pytest: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=merged_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        dt = round(time.monotonic() - t0, 2)
        combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        status = "passed" if proc.returncode == 0 else "failed"
        res: Dict[str, Any] = {
            "name": name,
            "tier": tier,
            "status": status,
            "returncode": proc.returncode,
            "elapsed_s": dt,
            "cmd": " ".join(cmd),
        }
        if parse_pytest:
            res["pytest_counts"] = _parse_pytest_counts(combined)
        res["summary_line"] = _tail(combined, 1) if combined else ""
        if status != "passed":
            res["failure_tail"] = _tail(combined, 40)
        print(f"[verify] {name}: {status} ({dt:.2f}s)", flush=True)
        return res
    except subprocess.TimeoutExpired as exc:
        dt = round(time.monotonic() - t0, 2)
        def _as_text(val: Any) -> str:
            if val is None:
                return ""
            if isinstance(val, bytes):
                return val.decode("utf-8", errors="replace")
            return str(val)

        print(f"[verify] {name}: TIMEOUT after {timeout}s ({dt:.2f}s)", flush=True)
        return {
            "name": name,
            "tier": tier,
            "status": "failed",
            "returncode": -1,
            "elapsed_s": dt,
            "cmd": " ".join(cmd),
            "summary_line": f"TIMEOUT after {timeout}s",
            "failure_tail": _tail(_as_text(exc.stdout) + "\n" + _as_text(exc.stderr), 30),
        }


def run_tier0(
    base_commit: str,
    *,
    worktree: bool,
    require_ruff: bool,
    python_bin: str,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    py_env = {
        "FLEXKV_CHECK_WORKTREE": "1" if worktree else "0",
        "FLEXKV_REQUIRE_RUFF": "1" if require_ruff else "0",
    }
    # Ensure tools in the active Python venv (ty, ruff) are on PATH without dereferencing the venv symlink.
    venv_bin = str(pathlib.Path(python_bin).parent)
    py_env["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"

    results.append(
        _run_step(
            "tier0.python_static_ty_ruff",
            0,
            ["bash", "scripts/ci/check-python.sh", base_commit, "HEAD"],
            env=py_env,
            timeout=240,
        )
    )
    results.append(
        _run_step(
            "tier0.integration_contracts",
            0,
            [python_bin, "scripts/ci/check-integration-contracts.py"],
            timeout=60,
        )
    )
    results.append(
        _run_step(
            "tier0.test_governance",
            0,
            [python_bin, "scripts/ci/check-test-governance.py", "--base", base_commit],
            timeout=60,
        )
    )
    results.append(
        _run_step(
            "tier0.cpp_cpu_tests",
            0,
            ["bash", "scripts/ci/check-cpp-cpu.sh"],
            timeout=240,
        )
    )
    return results


def run_tier1(python_bin: str, *, include_linux_only: Optional[bool] = None) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tiers = manifest["tiers"]

    test_env = {
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'tests'}",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Strictly isolate Tier 1 from GPU runtimes (prevents ROCm KFD / CUDA
        # context initialization deadlocking os.fork() on GPU dev boxes) and
        # cap OpenMP thread fan-out on high-core-count servers.
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    }
    is_linux = sys.platform.startswith("linux") if include_linux_only is None else include_linux_only

    tasks: List[tuple[str, Any]] = []

    # 1. Main CPU batch (98 files in one pytest process -> fast!)
    batch_files = list(tiers.get("tier1_cpu", []))
    if batch_files:
        batch_cmd = [
            python_bin, "-m", "pytest", "-q", "--tb=short",
            "-p", "flexkv_cpu_test_support",
        ]
        if os.environ.get("FLEXKV_CI_SKIP_MICROBENCH") == "1":
            batch_cmd.extend(["-m", "not benchmark"])
        batch_cmd.extend(batch_files)
        tasks.append((
            "tier1.cpu_unit_and_state_machine_batch",
            lambda bc=batch_cmd: _run_step(
                "tier1.cpu_unit_and_state_machine_batch",
                1,
                bc,
                env=test_env,
                timeout=360,
                parse_pytest=True,
            ),
        ))

    # 2. Isolated CPU files (module-level sys.modules overrides or pytest_plugins)
    for rel in tiers.get("tier1_cpu_isolated", []):
        stem = pathlib.Path(rel).stem
        step_name = f"tier1.cpu_isolated.{stem}"
        tasks.append((
            step_name,
            lambda sn=step_name, r=rel: _run_step(
                sn,
                1,
                [
                    python_bin, "-m", "pytest", "-q", "--tb=short",
                    "-p", "flexkv_cpu_test_support",
                    r,
                ],
                env=test_env,
                timeout=120,
                parse_pytest=True,
            ),
        ))

    # 3. Linux-only CPU unit tests + 4-rank real Gloo distributed contract
    linux_files = list(tiers.get("tier1_cpu_linux", []))
    if is_linux:
        # Split slow subprocess-respawn HA files into their own parallel bucket
        # so fast eventfd/NUMA tests and slow spawn tests run concurrently.
        slow_linux = [f for f in linux_files if "worker_isolation" in f]
        fast_linux = [f for f in linux_files if f not in slow_linux]
        if fast_linux:
            tasks.append((
                "tier1.cpu_linux_eventfd_and_numa",
                lambda fl=fast_linux: _run_step(
                    "tier1.cpu_linux_eventfd_and_numa",
                    1,
                    [
                        python_bin, "-m", "pytest", "-q", "--tb=short",
                        "-p", "flexkv_cpu_test_support",
                        *fl,
                    ],
                    env=test_env,
                    timeout=180,
                    parse_pytest=True,
                ),
            ))
        for rel in slow_linux:
            stem = pathlib.Path(rel).stem
            step_name = f"tier1.cpu_linux.{stem}"
            # Schedule the heaviest spawn-based suite first (LPT) to minimize makespan.
            tasks.insert(0, (
                step_name,
                lambda sn=step_name, r=rel: _run_step(
                    sn,
                    1,
                    [
                        python_bin, "-m", "pytest", "-q", "--tb=short",
                        "-p", "flexkv_cpu_test_support",
                        r,
                    ],
                    env=test_env,
                    timeout=420,
                    parse_pytest=True,
                ),
            ))
        gloo_cmd = [
            python_bin, "-c",
            "import flexkv_cpu_test_support; flexkv_cpu_test_support.load_control_plane(); "
            "import runpy; runpy.run_path('tests/run_sglang_batched_mapping_distributed.py', run_name='__main__')",
        ]
        tasks.append((
            "tier1.gloo_4rank_batch_restore_contract",
            lambda: _run_step(
                "tier1.gloo_4rank_batch_restore_contract",
                1,
                gloo_cmd,
                env=test_env,
                timeout=240,
            ),
        ))

    eff_cpus = _effective_cpu_count()
    default_workers = 1 if eff_cpus <= 4 else (2 if eff_cpus <= 8 else 4)
    max_workers = max(1, min(len(tasks), int(os.environ.get("FLEXKV_CI_WORKERS", str(default_workers)))))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [(name, pool.submit(fn)) for name, fn in tasks]
            for _, fut in futures:
                results.append(fut.result())
    else:
        for _, fn in tasks:
            results.append(fn())

    if not is_linux:
        results.append({
            "name": "tier1.cpu_linux_eventfd_numa_ha",
            "tier": 1,
            "status": "skipped",
            "returncode": 0,
            "elapsed_s": 0.0,
            "summary_line": (
                f"Skipped on {sys.platform} "
                f"({len(linux_files)} Linux eventfd/NUMA/spawn test files; runs in Linux CI)"
            ),
        })
        results.append({
            "name": "tier1.gloo_4rank_batch_restore_contract",
            "tier": 1,
            "status": "skipped",
            "returncode": 0,
            "elapsed_s": 0.0,
            "summary_line": f"Skipped on {sys.platform} (requires Linux eventfd + 4-rank Gloo; runs in Linux CI)",
        })

    return results


def run_tier2(
    python_bin: str,
    preflight: Dict[str, Any],
    *,
    strict_tier2: bool,
    backend: str,
    model_path: Optional[str],
    skip_build: bool,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    has_gpu = preflight["gpu"]["vendor"] != "none" and bool(preflight["gpu"]["selected"])
    has_toolchain = bool(preflight["toolchains"]["nvcc"] or preflight["toolchains"]["hipcc"])

    if not skip_build:
        if has_toolchain:
            results.append(
                _run_step(
                    "tier2.native_build_dual_arch",
                    2,
                    ["bash", "scripts/ci/check-native-build.sh", "--backend", backend],
                    env={"PYTHON_BIN": python_bin},
                    timeout=900,
                )
            )
        else:
            results.append({
                "name": "tier2.native_build_dual_arch",
                "tier": 2,
                "status": "failed" if strict_tier2 else "skipped",
                "returncode": 1 if strict_tier2 else 0,
                "elapsed_s": 0.0,
                "summary_line": "No CUDA (nvcc) or ROCm (hipcc) toolchain detected on host",
            })
        if results[-1]["status"] == "failed":
            return results

    if has_gpu:
        smoke_cmd = [python_bin, "scripts/ci/smoke_sglang_flexkv.py", "--mode", "all"]
        if model_path:
            smoke_cmd.extend(["--model-path", model_path])
        with tempfile.TemporaryDirectory(prefix="flexkv-tier2-") as directory:
            smoke_report = pathlib.Path(directory) / "smoke.json"
            smoke_cmd.extend(["--json-out", str(smoke_report)])
            smoke_result = _run_step(
                "tier2.gpu_dataplane_and_sglang_e2e_smoke",
                2,
                smoke_cmd,
                timeout=420,
            )
            if smoke_report.is_file():
                checks = json.loads(smoke_report.read_text(encoding="utf-8"))["checks"]
                smoke_result["smoke_checks"] = checks
                smoke_result["summary_line"] = ", ".join(
                    f"{name}={check['status']}" for name, check in checks.items()
                )
                if strict_tier2 and any(check["status"] != "passed" for check in checks.values()):
                    smoke_result["status"] = "failed"
                    smoke_result["returncode"] = 1
                    smoke_result.setdefault("failure_tail", smoke_result["summary_line"])
            results.append(smoke_result)
    else:
        results.append({
            "name": "tier2.gpu_dataplane_and_sglang_e2e_smoke",
            "tier": 2,
            "status": "failed" if strict_tier2 else "skipped",
            "returncode": 1 if strict_tier2 else 0,
            "elapsed_s": 0.0,
            "summary_line": "No free GPU detected on host (run on CUDA/ROCm GPU runner or dev box)",
        })

    return results


def render_markdown_summary(evidence: Dict[str, Any]) -> str:
    lines: List[str] = []
    overall = evidence["status"].upper()
    badge = "PASS" if overall == "PASSED" else "FAIL"
    lines.append(f"## FlexKV Verification Evidence Card — `{badge}`")
    lines.append("")
    lines.append(
        f"- **Commit**: `{evidence['git']['head_short']}` (base: `{evidence['git']['base']}`) | "
        f"**Platform**: `{evidence['host']['platform']}/{evidence['host']['arch']}` | "
        f"**GPU**: `{evidence['preflight']['gpu']['vendor']}` "
        f"(selected: `{evidence['preflight']['gpu']['selected']}`)"
    )
    lines.append(
        f"- **Tiers requested**: `{evidence['tiers_requested']}` | "
        f"**Total elapsed**: `{evidence['total_elapsed_s']}s` | "
        f"**Timestamp (UTC)**: `{evidence['timestamp_utc']}`"
    )
    lines.append("")
    lines.append("| Tier | Check | Status | Time | Summary |")
    lines.append("| :---: | :--- | :---: | ---: | :--- |")
    for item in evidence["checks"]:
        summary = item.get("summary_line", "").replace("|", "\\|")
        if len(summary) > 100:
            summary = summary[:97] + "..."
        lines.append(
            f"| T{item['tier']} | `{item['name']}` | **{item['status']}** | "
            f"{item['elapsed_s']:.2f}s | {summary} |"
        )

    failures = [c for c in evidence["checks"] if c["status"] == "failed"]
    if failures:
        lines.append("")
        lines.append("### Failure Diagnostics")
        for f in failures:
            lines.append(f"#### `{f['name']}` (rc={f['returncode']})")
            lines.append("```text")
            lines.append(f.get("failure_tail", f.get("summary_line", "")))
            lines.append("```")

    known = evidence.get("known_baseline_broken", {})
    if known:
        lines.append("")
        lines.append("### Tracked Pre-existing Master Regressions (Excluded from Gate)")
        for path, note in known.items():
            lines.append(f"- `{path}`: {note}")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="FlexKV unified 3-tier verification runner")
    parser.add_argument(
        "--tier",
        action="append",
        choices=["0", "1", "2", "all"],
        help="Verification tier(s) to execute (repeatable, default: 0 and 1)",
    )
    parser.add_argument("--base", default=None, help="Git base commit/ref for baseline-diff checks")
    parser.add_argument("--worktree", action="store_true", help="Include uncommitted local edits in Tier 0 checks")
    parser.add_argument("--require-ruff", action="store_true", help="Fail if ruff is not installed")
    parser.add_argument(
        "--strict-tier2",
        action="store_true",
        help="Fail Tier 2 instead of skipping when no GPU/toolchain",
    )
    parser.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm"])
    parser.add_argument("--model-path", default=None, help="Optional model path for Tier 2 SGLang E2E smoke")
    parser.add_argument("--skip-build", action="store_true", help="Skip native rebuild inside Tier 2")
    parser.add_argument("--preflight-only", action="store_true", help="Run preflight environment probe and exit")
    parser.add_argument("--evidence-out", default=None, help="Write structured JSON evidence to this path")
    parser.add_argument("--summary-out", default=None, help="Write Markdown MR evidence card to this path")
    args = parser.parse_args()

    t_start = time.monotonic()
    python_bin = sys.executable
    preflight = run_preflight(gpu_count=1, min_free_gib=4.0)

    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return 0

    if not args.tier:
        requested = [0, 1]
    elif "all" in args.tier:
        requested = [0, 1, 2]
    else:
        requested = sorted({int(t) for t in args.tier})

    base_commit = args.base or _resolve_default_base()
    checks: List[Dict[str, Any]] = []

    if 0 in requested:
        checks.extend(
            run_tier0(
                base_commit,
                worktree=args.worktree,
                require_ruff=args.require_ruff,
                python_bin=python_bin,
            )
        )
    if 1 in requested:
        checks.extend(run_tier1(python_bin))
    if 2 in requested:
        checks.extend(
            run_tier2(
                python_bin,
                preflight,
                strict_tier2=args.strict_tier2,
                backend=args.backend,
                model_path=args.model_path,
                skip_build=args.skip_build,
            )
        )

    manifest_notes = {}
    if MANIFEST_PATH.is_file():
        manifest_notes = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("notes", {})

    any_failed = any(c["status"] == "failed" for c in checks)
    source_sha = os.environ.get("FLEXKV_CI_SOURCE_SHA")
    evidence: Dict[str, Any] = {
        "schema_version": 1,
        "status": "failed" if any_failed else "passed",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "tiers_requested": requested,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
        "git": {
            "head": source_sha or _git_output("rev-parse", "HEAD"),
            "head_short": source_sha[:12] if source_sha else _git_output("rev-parse", "--short", "HEAD"),
            "branch": _git_output("rev-parse", "--abbrev-ref", "HEAD"),
            "base": base_commit,
        },
        "host": {
            "platform": sys.platform,
            "arch": platform.machine(),
            "python": platform.python_version(),
        },
        "preflight": preflight,
        "checks": checks,
        "known_baseline_broken": manifest_notes.get("known_baseline_broken", {}),
    }

    summary_md = render_markdown_summary(evidence)
    if args.evidence_out:
        out_p = pathlib.Path(args.evidence_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    if args.summary_out:
        sum_p = pathlib.Path(args.summary_out)
        sum_p.parent.mkdir(parents=True, exist_ok=True)
        sum_p.write_text(summary_md, encoding="utf-8")

    print(summary_md)
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
