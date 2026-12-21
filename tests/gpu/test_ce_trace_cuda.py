"""CE trace capture of native launches in a child process, then byte replay (b77071e)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _support.env import cuda_count, requires_c_ext, requires_cuda

pytestmark = [requires_cuda(), requires_c_ext]

HERE = Path(__file__).resolve()

CAPTURE = r'''
import os
import sys
from flexkv import c_ext
from flexkv.transfer.ce_replay import CETraceEntry, replay

def record(kind, direction, backend, adaptive):
    """A two-block, two-of-four-layer launch at rank offsets gpu=8 / cpu=16."""
    return {"schema_version": 1, "event": "transfer_launch", "trace_id": 1, "device": 0,
            "dropped_before": 0, "tensor_kind": kind, "transfer_backend": backend,
            "direction": direction, "num_blocks": 2, "start_layer_id": 1, "num_layers": 2,
            "total_num_layers": 4, "kv_dim": 2, "chunk_size_in_bytes": 16,
            "transfer_num_cta": 4,
            "strides": {"gpu_kv": 512, "gpu_block": 64, "gpu_layer": 2048,
                        "cpu_kv": 1024, "cpu_block": 64, "cpu_layer": 4096},
            "offsets": {"gpu": 8, "cpu": 16},
            "ce_config": {"segment_threshold": 8, "path_opt_enabled": adaptive,
                          "force_path": -1, "enable_memcpy2d": False,
                          "is_blockfirst": False, "num_kv_heads": 1, "gather_threads": 4,
                          "gather_nt": True},
            "ce_path_id": -1 if backend == "copy_engine" else None,
            "gpu_block_ids": [1, 3], "cpu_block_ids": [2, 5], "block_ids_truncated": False}

mode = sys.argv[1]
assert c_ext.ce_trace_enabled() == (mode != "disabled")
if mode == "write_failure":
    os.symlink("/dev/full", f"{os.environ['FLEXKV_CE_TRACE_FILE']}.{os.getpid()}.jsonl")

def capture():
    for kind in range(3):
        for direction in ("H2D", "D2H"):
            for backend, adaptive in (("copy_engine", False), ("copy_engine", True),
                                      ("sm_kernel", False)):
                entry = CETraceEntry(record(kind, direction, backend, adaptive))
                assert replay(entry)["byte_check"] == "passed"

if mode == "worker_exit":
    from types import SimpleNamespace
    from flexkv.transfer.workers.runtime import TransferWorkerBase
    class Worker(TransferWorkerBase):
        def __init__(self, *args):
            pass
        def run(self):
            capture()
        def launch_transfer(self, op):
            return True
        def shutdown(self):
            pass
    Worker._worker_process(0, None, None, None, SimpleNamespace(set=lambda: None))
    # multiprocessing can skip C++ static destructors: the worker's finally
    # must already have drained every record before this abrupt exit.
    os._exit(0)
capture()
assert c_ext.ce_trace_shutdown() == 0
assert c_ext.ce_trace_shutdown() == 0
'''


def _run(script, prefix, *args, trace="1", max_blocks="0"):
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", FLEXKV_CE_TRACE=trace,
               FLEXKV_CE_TRACE_FILE=str(prefix), FLEXKV_CE_TRACE_MAX_BLOCKS=max_blocks,
               PYTHONPATH=os.pathsep.join(str(p) for p in HERE.parents[:3]))
    result = subprocess.run([sys.executable, "-c", script, *args], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.mark.parametrize("mode", ["enabled", "disabled", "unwritable", "write_failure",
                                  "truncated", "worker_exit"])
def test_capture_replay_and_logging_failure(tmp_path, mode):
    from flexkv.transfer.ce_replay import load_trace, replay
    prefix = tmp_path / "capture"
    if mode == "unwritable":
        # A regular file used as a directory fails even for a root test runner.
        (tmp_path / "not-a-directory").write_text("x")
        prefix = tmp_path / "not-a-directory" / "capture"
    result = _run(CAPTURE, prefix, mode, trace="0" if mode == "disabled" else "1",
                  max_blocks="1" if mode == "truncated" else "0")
    paths = list(tmp_path.glob("capture.*.jsonl"))
    if mode in ("disabled", "unwritable", "write_failure"):
        assert len(paths) == (1 if mode == "write_failure" else 0)
        if mode != "disabled":
            assert "CE trace disabled" in result.stderr
        return
    assert len(paths) == 1
    entries = load_trace(paths[0])
    assert [e.record["trace_id"] for e in entries] == list(range(18))
    assert {e.record["tensor_kind"] for e in entries} == {0, 1, 2}
    for entry in entries:
        assert entry.record["offsets"] == {"gpu": 8, "cpu": 16}
        assert entry.record["total_num_layers"] == 4
        assert entry.record["dropped_before"] == 0
        if mode == "truncated":
            with pytest.raises(ValueError, match="truncated"):
                entry.layout()
        else:
            assert replay(entry)["byte_check"] == "passed"
            if entry.record["transfer_backend"] == "copy_engine":
                assert replay(entry, per_block=True)["byte_check"] == "passed"


@pytest.mark.skipif(cuda_count() < 2, reason="needs 2 GPUs")
def test_region_and_tp_captures_replay(tmp_path):
    """Two-rank region-batch and TP-group launches, captured per worker file."""
    from flexkv.transfer.ce_replay import load_trace, replay
    script = r'''
from flexkv import c_ext
from test_transfer_kernels import test_region_batch_matches_per_group as run
for layout in ("LAYERFIRST", "BLOCKFIRST"):
    for kv_dim in (1, 2):
        for ce in (False, True):
            run(layout, kv_dim, ce)
assert c_ext.ce_trace_shutdown() == 0
'''
    for _ in range(2):
        _run(script, tmp_path / "region")
    paths = list(tmp_path.glob("region.*.jsonl"))
    assert len(paths) == 2  # per-process files never interleave JSON lines
    for path in paths:
        entries = load_trace(path)
        assert {e.record["device"] for e in entries} == {0, 1}
        assert any(e.record["offsets"]["cpu"] > 0 for e in entries)
        assert len({e.record["tid"] for e in entries}) >= 2
        for entry in entries:
            assert replay(entry, device=entry.record["device"])["byte_check"] == "passed"
