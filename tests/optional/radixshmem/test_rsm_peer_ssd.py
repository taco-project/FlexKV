"""Peer SSD over NIXL (PEERSSD2H reads, H2PEERSSD writes) on io_uring-written blocks."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("nixl._api", reason="nixl not installed (pip install nixl)")
pytest.importorskip("flexkv.c_ext", reason="needs flexkv.c_ext (build FlexKV)")
import torch  # noqa: E402

from flexkv import c_ext  # noqa: E402
from flexkv.transfer.workers.peer_ssd_nixl import (NixlSSDEndpoint,  # noqa: E402
                                                   ssd_block_location)

BLOCK = 8192
BLOCK_512 = 8192 + 512   # only 512 B-aligned, like DeepSeek-V4's 1671680 B blocks
_port = [20000 + os.getpid() % 5000 * 2]


def _pattern(i, block):
    return np.random.default_rng(1000 + i).integers(0, 255, block, dtype=np.uint8)


def _engine_write(files, block, ids, cpu):
    ioctx = c_ext.SSDIOCTX(files, len(files), 64, 0)
    per_file = os.path.getsize(files[0][0]) // block
    ids = torch.tensor(ids, dtype=torch.int64)
    c_ext.transfer_kv_blocks_ssd(ioctx, torch.tensor([0], dtype=torch.int32), cpu.data_ptr(),
                                 ids, ids, block, 0, block, 0, block, block, False, per_file,
                                 1, 4, 1, ssd_io_opt=True)


def _endpoints(tmp_path, block, files_per_device=2, per_file=16):
    files = {0: [str(tmp_path / f"ssd_0_{f}.bin") for f in range(files_per_device)]}
    for path in files[0]:
        with open(path, "wb") as fh:
            fh.truncate(per_file * block)
    n = files_per_device * per_file
    _engine_write(files, block, list(range(n)),
                  torch.from_numpy(np.concatenate([_pattern(i, block) for i in range(n)])))
    port = _port[0] = _port[0] + 2
    ends = []
    for i, (buf, ssd) in enumerate([(np.zeros(block * 4, np.uint8), files),
                                    (np.zeros(block * n, np.uint8), {})]):
        ends.append(NixlSSDEndpoint(f"t{i}-{os.getpid()}-{port}", port=port + i,
                                    cpu_ptr=buf.ctypes.data, cpu_bytes=buf.nbytes,
                                    block_bytes=block, ssd_files=ssd, chunk_blocks=3, num_chunks=2))
        ends[-1].test_buf = buf     # the endpoint registered it: keep it alive
    ends[1].connect(ends[0].name, "127.0.0.1", port, 30)
    return ends[0], ends[1], buf, n


@pytest.fixture(params=[(BLOCK, "1"), (BLOCK_512, "1"), (BLOCK_512, "0")],
                ids=["direct", "aligned-direct-reads", "buffered"])
def pair(tmp_path, request, monkeypatch):
    block, direct_read = request.param
    monkeypatch.setenv("FLEXKV_NIXL_SSD_DIRECT_READ", direct_read)
    monkeypatch.setenv("FLEXKV_NIXL_SSD_DIRECT_ALIGN", "4096")
    server, client, dst, n = _endpoints(tmp_path, block)
    yield server, client, dst, n, block
    client.close()
    server.close()


def _file_block(server, b, bs):
    path, off = ssd_block_location(server._files, b, bs)
    with open(path, "rb") as fh:
        fh.seek(off)
        return np.frombuffer(fh.read(bs), np.uint8)


def test_scattered_reads_and_writes_are_byte_exact_and_bad_blocks_fail(pair):
    server, client, cpu, n, bs = pair
    src, out = [7, 3, 30, 0, 12, 25, 25, 1], [31, 0, 5, 9, 2, 17, 18, 22]
    client.read(server.name, src, out, 30)
    for s, d in zip(src, out):
        assert np.array_equal(cpu[d * bs:(d + 1) * bs], _pattern(s, bs)), (s, d)
    for i, s in enumerate([4, 0, 9]):
        cpu[s * bs:(s + 1) * bs] = _pattern(500 + i, bs)
    client.write(server.name, [4, 0, 9], [30, 1, 11], 30)
    for i, d in enumerate([30, 1, 11]):
        assert np.array_equal(_file_block(server, d, bs), _pattern(500 + i, bs)), d
    with pytest.raises(RuntimeError, match="failed the write"):
        client.write(server.name, [0, 0], [3, n + 100], 30)
    assert np.array_equal(_file_block(server, 3, bs), _pattern(3, bs))   # nothing written
    with pytest.raises(RuntimeError, match="failed the read"):
        client.read(server.name, [0, n + 100], [0, 1], 30)


def test_a_stalled_peer_does_not_write_late_and_the_reader_reconnects(pair, monkeypatch):
    server, client, cpu, n, bs = pair
    serve = server._serve

    def stalled(sender, req, staging):
        monkeypatch.setattr(server, "_serve", serve)
        time.sleep(2.0)
        serve(sender, req, staging)
    monkeypatch.setattr(server, "_serve", stalled)
    client.retry_s = 1.0
    with pytest.raises(TimeoutError):
        client.read(server.name, [3], [3], 1)
    with pytest.raises(RuntimeError, match="dropped"):
        client.connect(server.name, "127.0.0.1", server.port, 5)
    time.sleep(2.5)
    assert not cpu[3 * bs:4 * bs].any()      # the given-up slot may be reused already
    client.connect(server.name, "127.0.0.1", server.port, 30)
    client.read(server.name, [4], [5], 30)
    assert np.array_equal(cpu[5 * bs:6 * bs], _pattern(4, bs))
