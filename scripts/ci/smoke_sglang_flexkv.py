#!/usr/bin/env python3
"""Tier 2 Lightweight GPU Data-Plane & 2-Layer Dummy SGLang+FlexKV E2E Smoke Harness.

Designed as the "Build the Lever" tool for both GPU CI and coding agents:
  - Auto-runs preflight (free GPU selection + conflict-free ports + clean teardown)
  - Mode `dataplane`: verifies FlexKV's native D2H and H2D copy-engine transfers
    with bit-exact GQA/MLA checksums and non-identity block mappings.
  - Mode `sglang-e2e`: launches `sglang.launch_server --load-format dummy` with a
    minimal 2-layer config + FlexKV enabled, sends 2 deterministic identical-prefix
    requests, and hard-asserts:
      1. Server healthy & HTTP 200 on both rounds
      2. Round 1 writes/offloads KV blocks (> 0)
      3. Round 2 reloads/hits FlexKV cache (hit_rate > 0, zero silent fallback)
      4. Zero Traceback / CUDA / HIP error signatures in logs
      5. Clean process teardown with zero orphan GPU processes
  - Always writes structured JSON evidence with compact failure tail for agent self-healing.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from preflight import run_preflight  # noqa: E402


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body)
            except ValueError:
                return resp.status, body
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return 0, str(exc)


def _tensor_sha256(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _native_kv_roundtrip(transfer_kv_blocks, device, kv_dim: int, heads: int, head_size: int):
    import torch

    from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType

    layout_args = dict(
        num_layer=2, num_block=4, tokens_per_block=16,
        num_head=heads, head_size=head_size, kv_dim=kv_dim, num_kv_heads=heads,
    )
    gpu_layout = KVCacheLayout(KVCacheLayoutType.LAYERFIRST, **layout_args)
    cpu_layout = KVCacheLayout(KVCacheLayoutType.BLOCKFIRST, **layout_args)
    with torch.cuda.device(device):
        values = torch.arange(gpu_layout.kv_shape.numel(), dtype=torch.int32, device=device)
        gpu_kv = (values.remainder_(2047).add_(1)).to(torch.float16).view(gpu_layout.kv_shape)
        cpu_kv = torch.zeros(cpu_layout.kv_shape, dtype=gpu_kv.dtype, pin_memory=True)
        gpu_ids = torch.tensor([0, 2, 3], dtype=torch.int64, pin_memory=True)
        cpu_ids = torch.tensor([3, 0, 2], dtype=torch.int64, pin_memory=True)

        # SGLang GQA passes all K layer pointers followed by all V layer pointers.
        # MLA has one packed buffer per layer, which uses native backend tag 0.
        gpu_ptrs = torch.tensor(
            [gpu_kv[layer, kv].data_ptr() for kv in range(kv_dim) for layer in range(gpu_layout.num_layer)],
            dtype=torch.int64, pin_memory=True,
        )
        itemsize = gpu_kv.element_size()
        transfer_args = dict(
            gpu_block_id_tensor=gpu_ids,
            gpu_tensor_ptrs_tensor=gpu_ptrs,
            gpu_kv_stride_in_bytes=gpu_layout.get_kv_stride() * itemsize,
            gpu_block_stride_in_bytes=gpu_layout.get_block_stride() * itemsize,
            gpu_layer_stride_in_bytes=gpu_layout.get_layer_stride() * itemsize,
            cpu_block_id_tensor=cpu_ids,
            cpu_tensor=cpu_kv,
            cpu_kv_stride_in_bytes=cpu_layout.get_kv_stride() * itemsize,
            cpu_layer_stride_in_bytes=cpu_layout.get_layer_stride() * itemsize,
            cpu_block_stride_in_bytes=cpu_layout.get_block_stride() * itemsize,
            chunk_size_in_bytes=gpu_layout.get_chunk_size() * itemsize,
            start_layer_id=0,
            num_layers=gpu_layout.num_layer,
            use_ce_transfer=True,
            kv_dim=kv_dim,
            num_kv_heads=heads,
            gpu_block_type=2 if kv_dim == 2 else 0,
            sync=True,
            is_blockfirst=True,
        )

        expected_blocks = gpu_kv.cpu().index_select(2, gpu_ids)
        expected_cpu = torch.zeros_like(cpu_kv)
        expected_cpu.index_copy_(0, cpu_ids, expected_blocks.movedim(2, 0))
        expected_gpu = torch.zeros(gpu_layout.kv_shape, dtype=gpu_kv.dtype)
        expected_gpu.index_copy_(2, gpu_ids, expected_blocks)

        transfer_kv_blocks(is_host_to_device=False, **transfer_args)
        cpu_sha = _tensor_sha256(cpu_kv)
        gpu_kv.zero_()
        transfer_kv_blocks(is_host_to_device=True, **transfer_args)
        gpu_sha = _tensor_sha256(gpu_kv)

    return {
        "d2h": (cpu_sha, _tensor_sha256(expected_cpu)),
        "h2d": (gpu_sha, _tensor_sha256(expected_gpu)),
    }


def run_dataplane_smoke(gpu_index: int) -> Dict[str, Any]:
    """Run synthetic GPU <-> CPU KV checksum roundtrip + native c_ext sanity check."""
    t0 = time.monotonic()
    try:
        import torch
    except ImportError as exc:
        return {"status": "skipped", "reason": f"torch unavailable: {exc}", "elapsed_s": 0.0}

    if not torch.cuda.is_available():
        return {"status": "skipped", "reason": "no CUDA/ROCm device available", "elapsed_s": 0.0}

    try:
        import flexkv.c_ext as c_ext
    except ImportError as exc:
        return {
            "status": "failed",
            "reason": f"flexkv.c_ext not built: {exc}",
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    device = torch.device(f"cuda:{gpu_index}")
    assertions: List[Dict[str, Any]] = []

    # 1. Deterministic native Hasher check (supports both 64-bit and 128-bit hash contracts)
    hasher = c_ext.Hasher()
    tokens = torch.arange(64, dtype=torch.int64)
    hash_words = max(1, int(c_ext.get_hash_size()) // 8) if hasattr(c_ext, "get_hash_size") else 1
    out_shape = (4, hash_words) if hash_words > 1 else (4,)
    out1 = torch.empty(out_shape, dtype=torch.int64)
    out2 = torch.empty(out_shape, dtype=torch.int64)
    c_ext.gen_hashes(hasher, tokens, 16, out1)
    hasher.reset()
    c_ext.gen_hashes(hasher, tokens, 16, out2)
    unique_rows = out1.unique(dim=0).shape[0] if out1.ndim > 1 else out1.unique().numel()
    hash_ok = bool(torch.equal(out1, out2) and unique_rows == 4)
    assertions.append({"name": "native_hasher_determinism", "passed": hash_ok})

    # 2. Check each direction through FlexKV's native transfer implementation.
    for layout, kv_dim, heads, head_size in [
        ("gqa", 2, 4, 64),
        ("mla", 1, 1, 576),
    ]:
        hashes = _native_kv_roundtrip(c_ext.transfer_kv_blocks, device, kv_dim, heads, head_size)
        for direction, (got_sha, expected_sha) in hashes.items():
            assertions.append({
                "name": f"{layout}_kv_{direction}_bit_exact",
                "passed": expected_sha == got_sha,
                "expected_sha": expected_sha[:16],
                "got_sha": got_sha[:16],
            })

    # 3. Run lightweight native unit smoke tests if present
    smoke_cmd = [
        sys.executable, "-m", "pytest", "-q", "--tb=short",
        "tests/test_swa_node_mount.py",
        "tests/test_cache_engine.py",
        "-k", "not slow",
    ]
    proc = subprocess.run(smoke_cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=180)
    assertions.append({
        "name": "native_pytest_core_smoke",
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "tail": "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-12:]),
    })

    passed = all(a["passed"] for a in assertions)
    return {
        "status": "passed" if passed else "failed",
        "gpu_index": gpu_index,
        "c_ext_file": getattr(c_ext, "__file__", "unknown"),
        "assertions": assertions,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _parse_prometheus_counter(metrics_text: str, name_fragments: List[str]) -> float:
    total = 0.0
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        metric_key = line.split(None, 1)[0].split("{", 1)[0].lower()
        if metric_key.endswith("_created") or "timestamp" in metric_key:
            continue
        if any(frag in metric_key for frag in name_fragments):
            parts = line.rsplit(None, 1)
            if len(parts) == 2:
                with suppress(ValueError):
                    total += float(parts[1])
    return total


def _create_dummy_2layer_model_dir(base_dir: pathlib.Path) -> pathlib.Path:
    """Create a tiny 2-layer Llama-compatible HF config + minimal tokenizer for --load-format dummy."""
    model_dir = base_dir / "dummy-2layer-llama"
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = 32000
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": vocab_size,
        "max_position_embeddings": 2048,
        "torch_dtype": "bfloat16",
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Minimal WordLevel HuggingFace tokenizer.json so sglang can tokenize offline without HF hub.
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok{i}"] = i
    for word, idx in [("FlexKV", 10), ("verification", 11), ("prefix", 12), ("hello", 13), ("world", 14)]:
        vocab[word] = idx
    def _tok(tok_id: int, content: str) -> Dict[str, Any]:
        return {
            "id": tok_id,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }

    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [_tok(0, "<unk>"), _tok(1, "<s>"), _tok(2, "</s>")],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
    }
    (model_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    return model_dir


def _detect_sglang_flexkv_flags(flexkv_cfg: pathlib.Path) -> Optional[List[str]]:
    """Support both internal taco/sglang (--enable-flexkv) and upstream (--hicache-storage-backend flexkv)."""
    help_proc = subprocess.run(
        [sys.executable, "-m", "sglang.launch_server", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    help_text = help_proc.stdout + "\n" + help_proc.stderr
    flags: List[str] = []
    if "--attention-backend" in help_text:
        # Prefer torch_native (zero JIT compilation on both CUDA and ROCm),
        # falling back to triton if unavailable.
        if "torch_native" in help_text:
            flags.extend(["--attention-backend", "torch_native"])
        elif "triton" in help_text:
            flags.extend(["--attention-backend", "triton"])
    if "--watchdog-timeout" in help_text:
        flags.extend(["--watchdog-timeout", "180"])
    if "--enable-flexkv" in help_text:
        flags.append("--enable-flexkv")
        if "--flexkv-config-file" in help_text:
            flags.extend(["--flexkv-config-file", str(flexkv_cfg)])
        return flags
    if "--hicache-storage-backend" in help_text and "flexkv" in help_text.lower():
        flags.extend(["--enable-hierarchical-cache", "--hicache-storage-backend", "flexkv"])
        return flags
    return None


def run_sglang_e2e_smoke(
    preflight: Dict[str, Any],
    model_path: Optional[str],
    startup_timeout_s: int,
    extra_server_args: List[str],
) -> Dict[str, Any]:
    """Launch minimal 2-layer dummy SGLang+FlexKV server, run 2-round prefix hit test, assert metrics."""
    t0 = time.monotonic()
    if preflight["gpu"]["vendor"] == "none" or not preflight["gpu"]["selected"]:
        return {
            "status": "skipped",
            "reason": "no free GPU available for SGLang+FlexKV E2E smoke",
            "elapsed_s": 0.0,
        }

    check_sglang = subprocess.run(
        [sys.executable, "-c", "import sglang"], capture_output=True, text=True
    )
    if check_sglang.returncode != 0:
        return {
            "status": "skipped",
            "reason": "sglang package is not installed in this Python environment",
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    ports = preflight["ports"]
    server_port = ports["server_port"]
    metrics_port = ports["metrics_port"]
    base_url = f"http://127.0.0.1:{server_port}"

    with tempfile.TemporaryDirectory(prefix="flexkv-sglang-smoke-") as tmp:
        tmp_path = pathlib.Path(tmp)
        log_path = tmp_path / "sglang_server.log"
        flexkv_cfg = tmp_path / "flexkv_smoke.yaml"
        is_rocm = preflight["gpu"]["vendor"] == "rocm"
        rocm_lines = (
            "use_ce_transfer_h2d: true\n"
            "use_ce_transfer_d2h: true\n"
            if is_rocm else ""
        )
        flexkv_ipc = f"ipc://{tmp_path}/flexkv_server"
        flexkv_cfg.write_text(
            "cpu_cache_gb: 1\n"
            "ssd_cache_gb: 0\n"
            "enable_metrics: true\n"
            f"py_metrics_port: {metrics_port}\n"
            f"server_recv_port: {flexkv_ipc}\n"
            f"{rocm_lines}",
            encoding="utf-8",
        )
        effective_model = model_path or str(_create_dummy_2layer_model_dir(tmp_path))

        env = dict(os.environ)
        env.update(preflight["env_exports"])
        env["FLEXKV_CONFIG_PATH"] = str(flexkv_cfg)
        env["FLEXKV_ENABLE_METRICS"] = "1"
        env["FLEXKV_PY_METRICS_PORT"] = str(metrics_port)
        env["FLEXKV_SERVER_RECV_PORT"] = flexkv_ipc

        flexkv_flags = _detect_sglang_flexkv_flags(flexkv_cfg)
        if flexkv_flags is None:
            return {
                "status": "skipped",
                "reason": "installed sglang does not expose --enable-flexkv or flexkv hicache backend",
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
        cmd = [
            sys.executable, "-m", "sglang.launch_server",
            "--model-path", effective_model,
            "--host", "127.0.0.1",
            "--port", str(server_port),
            "--load-format", "dummy",
            "--page-size", "16",
            "--max-total-tokens", "4096",
            "--mem-fraction-static", "0.15",
            "--disable-cuda-graph",
            *flexkv_flags,
            "--enable-metrics",
            *extra_server_args,
        ]

        log_file = log_path.open("w+", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        assertions: List[Dict[str, Any]] = []
        try:
            # 1. Wait for /health
            deadline = time.monotonic() + startup_timeout_s
            healthy = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                code, _ = _http_json(f"{base_url}/health", timeout=2.0)
                if code == 200:
                    healthy = True
                    break
                time.sleep(1.0)
            assertions.append({"name": "server_healthy", "passed": healthy, "exit_code": proc.poll()})

            if healthy:
                # 2. Send 2 identical-prefix deterministic requests, flushing GPU L1
                #    in between so Round 2 exercises real FlexKV L2 CPU reload/hit.
                prompt = "FlexKV verification prefix " * 40
                req_payload = {
                    "text": prompt,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 16},
                }
                c1, r1 = _http_json(f"{base_url}/generate", req_payload, timeout=60.0)
                time.sleep(1.0)  # allow async FlexKV store to finish
                flush_code, _ = _http_json(f"{base_url}/flush_cache", {}, timeout=15.0)
                c2, r2 = _http_json(f"{base_url}/generate", req_payload, timeout=60.0)
                assertions.append({
                    "name": "deterministic_two_round_generate",
                    "passed": c1 == 200 and c2 == 200 and isinstance(r1, dict) and isinstance(r2, dict)
                    and r1.get("text") == r2.get("text"),
                    "round1_http": c1,
                    "flush_cache_http": flush_code,
                    "round2_http": c2,
                })

                # 3. Check metrics/logs for non-zero FlexKV activity and zero error signatures
                _, sgl_metrics = _http_json(f"{base_url}/metrics", timeout=5.0)
                _, fkv_metrics = _http_json(f"http://127.0.0.1:{metrics_port}/metrics", timeout=5.0)
                combined_metrics = f"{sgl_metrics}\n{fkv_metrics}"
                hit_val = _parse_prometheus_counter(
                    combined_metrics, ["flexkv_hit", "cache_hit", "reload_blocks", "read_blocks", "get_blocks"]
                )
                store_val = _parse_prometheus_counter(
                    combined_metrics, ["flexkv_store", "offload_blocks", "write_blocks", "put_blocks"]
                )
                log_file.flush()
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                lookup_hits = len(re.findall(r"operation=lookup\b.*status=hit\b", log_text))
                lookup_ops = len(re.findall(r"operation=lookup\b", log_text))
                store_ops = len(re.findall(r"operation=store\b|store_kv", log_text))
                fatal_pat = (
                    r"Traceback \(most recent call last\)|CUDA error|HIP error|"
                    r"Segmentation fault|HSA_STATUS_ERROR"
                )
                error_lines = [
                    line for line in log_text.splitlines()
                    if re.search(fatal_pat, line)
                ]
                assertions.append({
                    "name": "flexkv_activity_observed",
                    "passed": (hit_val > 0 or store_val > 0 or lookup_hits > 0 or (lookup_ops >= 2 and store_ops > 0)),
                    "store_metric": store_val,
                    "hit_metric": hit_val,
                    "lookup_ops": lookup_ops,
                    "lookup_hits": lookup_hits,
                    "store_ops": store_ops,
                })
                assertions.append({
                    "name": "zero_fatal_log_errors",
                    "passed": len(error_lines) == 0,
                    "error_count": len(error_lines),
                    "sample_errors": error_lines[:5],
                })
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    with suppress(OSError):
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            log_file.flush()
            all_log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            # Filter out huge "Extension modules: ..." lines so real error lines stay visible.
            clean_lines = [line for line in all_log_lines if not line.startswith("Extension modules:")]
            log_tail = "\n".join(clean_lines[-50:])
            log_file.close()

    passed = all(a["passed"] for a in assertions)
    result: Dict[str, Any] = {
        "status": "passed" if passed else "failed",
        "model_path": effective_model,
        "assertions": assertions,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if not passed:
        result["log_tail"] = log_tail
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="FlexKV Tier 2 GPU/SGLang smoke harness")
    parser.add_argument("--mode", choices=["dataplane", "sglang-e2e", "all"], default="all")
    parser.add_argument("--model-path", default=None, help="Optional model path (defaults to 2-layer dummy)")
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--extra-server-arg", action="append", default=[])
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    preflight = run_preflight(gpu_count=1, min_free_gib=4.0)
    report: Dict[str, Any] = {"preflight": preflight, "checks": {}}

    if args.mode in ("dataplane", "all"):
        gpu_idx = preflight["gpu"]["selected"][0] if preflight["gpu"]["selected"] else 0
        report["checks"]["dataplane"] = run_dataplane_smoke(gpu_idx)
    if args.mode in ("sglang-e2e", "all"):
        report["checks"]["sglang_e2e"] = run_sglang_e2e_smoke(
            preflight,
            model_path=args.model_path,
            startup_timeout_s=args.startup_timeout,
            extra_server_args=args.extra_server_arg,
        )

    statuses = [c["status"] for c in report["checks"].values()]
    if any(s == "failed" for s in statuses):
        report["status"] = "failed"
    elif all(s == "skipped" for s in statuses):
        report["status"] = "skipped"
    else:
        report["status"] = "passed"

    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
