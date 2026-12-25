"""Microbenchmark for SSDIOCTX io_uring ring-pool scaling across threads.

Compares pool sizes (e.g. --pool-sizes 1 16) on the same code path while threads
call c_ext.transfer_kv_blocks_ssd concurrently on one SSDIOCTX. Uses 4 KiB-aligned
buffers so O_DIRECT bypasses the page cache.

Usage (pass a directory on ext4/XFS; default temp dir):
    python benchmarks/microbenchmark_iouring_ring_pool.py --dir /path/on/ext4
"""
import argparse
import os
import shutil
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from flexkv import c_ext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=None,
                        help="Directory on an O_DIRECT-capable filesystem (e.g. ext4)")
    parser.add_argument("--pool-sizes", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--num-files", type=int, default=8)
    parser.add_argument("--file-size-mib", type=int, default=512)
    parser.add_argument("--block-kib", type=int, default=64)
    parser.add_argument("--blocks-per-call", type=int, default=32)
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args()

    block_bytes = args.block_kib * 1024
    blocks_per_file = (args.file_size_mib * 1024 * 1024) // block_bytes
    blocks_per_call = args.blocks_per_call
    bytes_per_call = blocks_per_call * block_bytes

    tmp_dir = tempfile.mkdtemp(prefix="flexkv-iouring-bench-", dir=args.dir)
    try:
        paths = []
        unit = b"\x5a" * (block_bytes * 1024)
        for f in range(args.num_files):
            p = os.path.join(tmp_dir, f"data_{f}.bin")
            with open(p, "wb") as fp:
                for _ in range(blocks_per_file // 1024):
                    fp.write(unit)
                fp.flush()
                os.fsync(fp.fileno())
            paths.append(p)

        files = {0: paths}
        layer_ids = torch.tensor([0], dtype=torch.int32)
        cpu_ids = torch.arange(blocks_per_call, dtype=torch.int64)

        def run_config(max_rings, nthreads):
            ioctx = c_ext.SSDIOCTX(files, 1, 256, 0, max_rings)
            # Over-allocate and align base address to 4096 for O_DIRECT.
            backing = [
                torch.empty(bytes_per_call + 8192, dtype=torch.uint8)
                for _ in range(nthreads)
            ]
            ptrs = [(b.data_ptr() + 4095) & ~4095 for b in backing]

            def worker(tid):
                ptr = ptrs[tid]
                batches = []
                for it in range(args.iters):
                    ssd = [
                        ((tid + b + it) % args.num_files)
                        + args.num_files * ((tid * 131 + it * 37 + b * 53) % blocks_per_file)
                        for b in range(blocks_per_call)
                    ]
                    batches.append(torch.tensor(ssd, dtype=torch.int64))
                start = time.perf_counter()
                for it in range(args.iters):
                    c_ext.transfer_kv_blocks_ssd(
                        ioctx, layer_ids, ptr, batches[it], cpu_ids,
                        block_bytes, block_bytes, block_bytes, block_bytes,
                        block_bytes, block_bytes, True, blocks_per_file,
                        1, 1, 1, False,
                    )
                return args.iters * bytes_per_call

            with ThreadPoolExecutor(max_workers=nthreads) as ex:
                list(ex.map(worker, range(nthreads)))  # warmup

            times, totals = [], 0
            for _ in range(3):
                with ThreadPoolExecutor(max_workers=nthreads) as ex:
                    t0 = time.perf_counter()
                    totals = sum(ex.map(worker, range(nthreads)))
                    times.append(time.perf_counter() - t0)
            dt = statistics.median(times)
            return totals / (2 ** 20) / dt, (totals / block_bytes) / dt

        for pool in args.pool_sizes:
            print(f"=== max_iouring_rings={pool} ===", flush=True)
            t1_mbs = None
            for nt in args.threads:
                mbs, iops = run_config(pool, nt)
                if t1_mbs is None:
                    t1_mbs = mbs
                print(
                    f"threads={nt:2d}  read_MB_s={mbs:8.1f}  IOPS={iops:8.0f}  "
                    f"speedup_vs_t1={mbs / t1_mbs:.2f}x",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
