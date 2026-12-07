#!/usr/bin/env python3
"""Preflight environment coordinator for FlexKV + SGLang verification.

Eliminates manual environment coordination between humans and coding agents:
  - Detects GPU backend (CUDA / ROCm / CPU-only) and per-GPU free memory
  - Auto-selects the least-loaded free GPU(s)
  - Allocates conflict-free localhost TCP ports
  - Checks whether compiled flexkv.c_ext is stale relative to csrc/
  - Detects (and optionally cleans) stale sglang/flexkv processes owned by current user
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import pathlib
import platform
import shutil
import signal
import socket
import subprocess
import sys
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _run_quiet(cmd: List[str], timeout: int = 10) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""


def probe_ci_slot(host_slot: str) -> Dict[str, Any]:
    # SMI may expose host indices. The container's assigned device is PyTorch ordinal 0.
    # Probe in a child process so its GPU context is released before running the tests.
    query = """
import json
import torch

count = torch.cuda.device_count()
result = {"visible_count": count, "gpus": []}
if count == 1:
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    result["gpus"].append({
        "index": 0,
        "name": props.name,
        "uuid": str(props.uuid),
        "free_mib": free // (1024 ** 2),
        "total_mib": total // (1024 ** 2),
        "util_pct": 0,
    })
    result["vendor"] = "rocm" if torch.version.hip else "cuda"
print(json.dumps(result))
"""
    rc, out = _run_quiet([sys.executable, "-c", query], timeout=30)
    info = json.loads(out.splitlines()[-1]) if rc == 0 and out else {"gpus": [], "visible_count": None}
    return {"vendor": "none", "env_var": None, "host_slot": host_slot, **info}


def probe_gpus() -> Dict[str, Any]:
    """Detect NVIDIA CUDA or AMD ROCm GPUs and free memory in MiB."""
    if (host_slot := os.environ.get("FLEXKV_CI_GPU_SLOT")) is not None:
        return probe_ci_slot(host_slot)

    if shutil.which("nvidia-smi"):
        rc, out = _run_quiet([
            "nvidia-smi",
            "--query-gpu=index,name,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        if rc == 0 and out:
            gpus = []
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 5:
                    continue
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "free_mib": int(float(parts[2])),
                    "total_mib": int(float(parts[3])),
                    "util_pct": int(float(parts[4])),
                })
            return {"vendor": "cuda", "env_var": "CUDA_VISIBLE_DEVICES", "gpus": gpus}

    if shutil.which("rocm-smi"):
        rc, out = _run_quiet(["rocm-smi", "--showmeminfo", "vram", "--json"])
        if rc == 0 and out:
            try:
                raw = json.loads(out)
                gpus = []
                for idx, (card, info) in enumerate(sorted(raw.items())):
                    if not isinstance(info, dict):
                        continue
                    total_b = int(info.get("VRAM Total Memory (B)", 0))
                    used_b = int(info.get("VRAM Total Used Memory (B)", 0))
                    free_mib = max(0, (total_b - used_b) // (1024 * 1024))
                    total_mib = total_b // (1024 * 1024)
                    gpus.append({
                        "index": idx,
                        "name": card,
                        "free_mib": free_mib,
                        "total_mib": total_mib,
                        "util_pct": 0,
                    })
                if gpus:
                    return {"vendor": "rocm", "env_var": "HIP_VISIBLE_DEVICES", "gpus": gpus}
            except (ValueError, KeyError):
                pass

    return {"vendor": "none", "env_var": None, "gpus": []}


def select_free_gpus(gpu_info: Dict[str, Any], count: int, min_free_gib: float) -> List[int]:
    min_free_mib = int(min_free_gib * 1024)
    eligible = [g for g in gpu_info.get("gpus", []) if g["free_mib"] >= min_free_mib]
    eligible.sort(key=lambda g: (-g["free_mib"], g["util_pct"], g["index"]))
    return [g["index"] for g in eligible[:count]]


def allocate_free_ports(names: List[str]) -> Dict[str, int]:
    sockets = []
    ports: Dict[str, int] = {}
    try:
        for name in names:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            ports[name] = sock.getsockname()[1]
            sockets.append(sock)
    finally:
        for sock in sockets:
            sock.close()
    return ports


def check_native_extension_staleness(repo_root: pathlib.Path = REPO_ROOT) -> Dict[str, Any]:
    so_files = sorted((repo_root / "flexkv").glob("c_ext*.so"))
    if not so_files:
        return {"built": False, "needs_rebuild": True, "so_files": [], "latest_csrc_mtime": None}

    latest_so_mtime = max(p.stat().st_mtime for p in so_files)
    csrc_files = [
        p for p in (repo_root / "csrc").rglob("*")
        if p.is_file() and p.suffix in {".c", ".cc", ".cpp", ".cu", ".h", ".hh", ".hpp", ".cuh"}
    ]
    latest_csrc_mtime = max((p.stat().st_mtime for p in csrc_files), default=0.0)
    needs_rebuild = latest_csrc_mtime > latest_so_mtime
    return {
        "built": True,
        "needs_rebuild": needs_rebuild,
        "so_files": [str(p.relative_to(repo_root)) for p in so_files],
        "latest_so_mtime": round(latest_so_mtime, 2),
        "latest_csrc_mtime": round(latest_csrc_mtime, 2),
    }


def detect_stale_processes() -> List[Dict[str, Any]]:
    user = getpass.getuser()
    my_pid = os.getpid()
    parent_pid = os.getppid()
    rc, out = _run_quiet(["ps", "-u", user, "-o", "pid=,command="])
    if rc != 0 or not out:
        return []
    patterns = ("sglang.launch_server", "flexkv.server", "flexkv_server")
    stale = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in (my_pid, parent_pid):
            continue
        cmd = parts[1]
        if any(pat in cmd for pat in patterns) and "preflight.py" not in cmd:
            stale.append({"pid": pid, "cmd": cmd[:180]})
    return stale


def run_preflight(
    gpu_count: int = 1,
    min_free_gib: float = 4.0,
    clean_stale: bool = False,
) -> Dict[str, Any]:
    gpu_info = probe_gpus()
    selected_gpus = select_free_gpus(gpu_info, count=gpu_count, min_free_gib=min_free_gib)
    ports = allocate_free_ports(["server_port", "dist_port", "flexkv_meta_port", "metrics_port"])
    native = check_native_extension_staleness()
    stale = detect_stale_processes()
    cleaned: List[int] = []
    if clean_stale and stale:
        for item in stale:
            try:
                os.kill(item["pid"], signal.SIGTERM)
                cleaned.append(item["pid"])
            except OSError:
                pass

    venv_bin = str(pathlib.Path(sys.executable).parent)
    search_path = f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    toolchains = {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "arch": platform.machine(),
        "nvcc": shutil.which("nvcc", path=search_path),
        "hipcc": shutil.which("hipcc", path=search_path),
        "cmake": shutil.which("cmake", path=search_path),
        "ty": shutil.which("ty", path=search_path),
        "ruff": shutil.which("ruff", path=search_path),
        "pytest": shutil.which("pytest", path=search_path),
    }
    env_exports: Dict[str, str] = {}
    if gpu_info["env_var"] and selected_gpus:
        env_exports[gpu_info["env_var"]] = ",".join(str(i) for i in selected_gpus)

    return {
        "status": "ok",
        "toolchains": toolchains,
        "gpu": {
            **gpu_info,
            "selected": selected_gpus,
            "requested": gpu_count,
            "min_free_gib": min_free_gib,
        },
        "env_exports": env_exports,
        "ports": ports,
        "native_extension": native,
        "stale_processes": stale,
        "cleaned_pids": cleaned,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="FlexKV verification environment preflight")
    parser.add_argument("--gpus", type=int, default=1, help="Number of free GPUs to pick")
    parser.add_argument("--min-free-gb", type=float, default=4.0, help="Min free VRAM per GPU (GiB)")
    parser.add_argument("--clean-stale", action="store_true", help="Send SIGTERM to stale flexkv/sglang processes")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    result = run_preflight(
        gpu_count=args.gpus,
        min_free_gib=args.min_free_gb,
        clean_stale=args.clean_stale,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        g = result["gpu"]
        print(
            f"[preflight] platform={result['toolchains']['platform']}/{result['toolchains']['arch']} "
            f"python={result['toolchains']['python_version']} gpu_vendor={g['vendor']} "
            f"selected_gpus={g['selected']} native_built={result['native_extension']['built']} "
            f"needs_rebuild={result['native_extension']['needs_rebuild']}"
        )
        print(f"[preflight] ports={result['ports']}")
        if result["stale_processes"]:
            print(f"[preflight] WARNING: {len(result['stale_processes'])} stale process(es) detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
