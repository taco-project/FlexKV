"""NIXL transport for PEERSSD2H / H2PEERSSD: a peer's SSD blocks <-> this
node's CPU pool.

NIXL has no one-sided read of a remote file, so the node holding the blocks
does the I/O (the ``remote_storage_example`` pattern of nixl.git): the reader
sends a request notification naming the peer's SSD blocks and where they go in
its own CPU pool; the peer reads them from its SSD files into a staging buffer
with the POSIX file plugin and writes them over UCX straight into the reader's
CPU slots, one chunk while the next is read, then answers OK (or ER + reason).
A write (SSD global dedup) is the mirror image: the peer reads the writer's
CPU blocks over UCX into staging and writes them to its SSD files.

One :class:`NixlSSDEndpoint` per (node, pool) lives in the PEERSSD2H worker of
that pool. It is both sides: it serves this node's SSD to every peer (a
dispatcher thread routes notifications, server threads run the pipelines) and
reads peers' SSD into this node's CPU pool for the worker's ops.

Opt in with ``FLEXKV_REMOTE_SSD_READER=flexkv.transfer.workers.peer_ssd_nixl:make_reader``.
Every node publishes how to reach its endpoint (agent name, ip, port) next to
its SSD manifest; ``FLEXKV_NIXL_SSD_IP`` / ``FLEXKV_NIXL_SSD_PORT`` (port of the
FULL pool; SWA uses port + 1) / ``FLEXKV_NIXL_UCX_DEVICES`` /
``FLEXKV_NIXL_SSD_TIMEOUT_S`` tune it.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import json
import mmap
import os
import queue
import socket
import threading
import time
import uuid
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flexkv.common.debug import flexkv_logger
from flexkv.common.pool import PoolId
from flexkv.transfer import nixlutil
from flexkv.transfer.nixlutil import file_path_for_ssd_block, require_nixl

_REQ, _OK, _ERR = b"RQ", b"OK", b"ER"
_IDLE_SLEEP_S = 50e-6
_DIRECT_IO_ALIGN = 4096
_NOT_READY_LOG_EVERY_S = 30.0
_SENDER_METADATA_WAIT_S = 2.0   # a request may arrive just before its sender's metadata
# A peer restarted at the same address never answers the first metadata
# exchange after it (cross-host, measured with NIXL 1.5); a repeated one does.
# Each repeat waits twice as long as the last, up to the cap: NIXL runs all of
# an agent's exchanges on one thread, and a send to an unreachable host holds
# it for its 1 s connect timeout, so repeating every second would queue sends
# faster than the thread drains them and hold up every other peer's exchange.
_METADATA_RESEND_S = 1.0
_METADATA_RESEND_MAX_S = 8.0


class PeerUnavailable(RuntimeError):
    """An expected miss (this endpoint still starting, the peer not serving yet
    or backing off after a drop): the prefetch misses, no stack trace needed."""
    quiet = True


class _TransferFailed(RuntimeError):
    """NIXL returned a terminal error and released the handle."""


class UnconfirmedWrite(TimeoutError):
    uncertain = quiet = True


class PeerTimeout(TimeoutError):
    """A peer that did not answer in time (stalled, restarting): an expected
    miss like PeerUnavailable, logged without a stack trace."""
    quiet = True


@contextlib.contextmanager
def _peer_errors_expected(peer: str):
    """A peer that times out or whose connection broke (it died, restarted or
    stalled) is an expected miss, logged without a stack trace."""
    try:
        yield
    except PeerUnavailable:
        raise
    except TimeoutError as e:
        if getattr(e, "quiet", False):
            raise
        raise PeerTimeout(str(e)) from e
    except Exception as e:  # noqa: BLE001
        if type(e).__module__.startswith("nixl"):
            raise PeerUnavailable(f"[peer-ssd-nixl] {peer}: {e!r}") from e
        raise


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, "") or default)


def _default_ip() -> str:
    ip = os.getenv("FLEXKV_NIXL_SSD_IP", "")
    if ip:
        return ip
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _round_up(n: int, align: int) -> int:
    return (int(n) + align - 1) // align * align


def probe_direct_align(path: str) -> int:
    """Offset/length/address alignment an O_DIRECT I/O needs on ``path``: the
    device's logical block size (512 on most NVMe), else 4096 -- the same probe
    as FlexKV's io_uring engine (SSDIOCTX.get_direct_align).
    ``FLEXKV_NIXL_SSD_DIRECT_ALIGN`` overrides it."""
    forced = os.getenv("FLEXKV_NIXL_SSD_DIRECT_ALIGN", "")
    if forced:
        return int(forced)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        return _DIRECT_IO_ALIGN
    buf = mmap.mmap(-1, 2 * _DIRECT_IO_ALIGN)
    try:
        # 512-aligned but not 4096-aligned in offset and address.
        return 512 if os.preadv(fd, [memoryview(buf)[512:1024]], 512) == 512 else _DIRECT_IO_ALIGN
    except OSError:
        return _DIRECT_IO_ALIGN
    finally:
        os.close(fd)
        buf.close()


def use_direct_io(block_bytes: int, direct_align: int = _DIRECT_IO_ALIGN) -> bool:
    """Whether served reads and writes bypass the page cache: the same rule as
    FlexKV's own io_uring engine (csrc/transfer_ssd.cpp), O_DIRECT when blocks
    are multiples of the device's direct-I/O alignment. Writing a block buffered
    while the engine writes its neighbour (they share a page) with O_DIRECT
    could leave a stale page that a later writeback puts back on disk."""
    return int(block_bytes) % int(direct_align) == 0


def ssd_block_location(files: Dict[int, List[str]], block: int, block_bytes: int) -> Tuple[str, int]:
    """(file path, byte offset) of SSD block ``block``, as the io_uring engine
    addresses it: device ``block % num_devices``, then round-robin over that
    device's files."""
    num_devices = len(files)
    per_device = len(next(iter(files.values())))
    path, block_in_file = file_path_for_ssd_block(files, int(block), num_devices, per_device, 1)
    return path, block_in_file * int(block_bytes)


class _Staging:
    """Page-aligned host buffers, ``count`` of ``chunk_bytes`` each."""

    def __init__(self, count: int, chunk_bytes: int):
        self.count, self.chunk_bytes = count, chunk_bytes
        self._map = mmap.mmap(-1, count * chunk_bytes)
        self._view = np.frombuffer(self._map, dtype=np.uint8)
        self.base = int(self._view.ctypes.data)

    def ptr(self, i: int) -> int:
        return self.base + i * self.chunk_bytes


class NixlSSDEndpoint:
    """One NIXL agent serving this node's SSD blocks and reading peers' blocks
    into this node's CPU pool (``cpu_ptr``/``cpu_bytes``, ``block_bytes`` per
    block). SSD block ids address ``ssd_files`` exactly like the io_uring
    engine (one device per key, blocks round-robin over its files)."""

    def __init__(self,
                 name: str,
                 *,
                 port: int,
                 cpu_ptr: int,
                 cpu_bytes: int,
                 block_bytes: int,
                 ssd_files: Dict[int, List[str]],
                 ucx_devices: str = "",
                 chunk_blocks: int = 0,
                 num_chunks: int = 4,
                 num_servers: int = 2,
                 write_guard=None,
                 posix_params: Optional[Dict[str, str]] = None):
        require_nixl()
        self.name = name
        self._write_guard = write_guard
        self.port = int(port)
        self.block_bytes = int(block_bytes)
        self._cpu_ptr, self._cpu_bytes = int(cpu_ptr), int(cpu_bytes)
        self._files = {int(k): list(v) for k, v in ssd_files.items()}
        if chunk_blocks <= 0:  # ~32 MB chunks, at least one block
            chunk_blocks = max(1, (32 << 20) // self.block_bytes)
        self.chunk_blocks = int(chunk_blocks)

        agent = nixlutil.nixl_agent(name, nixlutil.nixl_agent_config(
            True, True, self.port, backends=[]))
        self.agent = agent
        agent.create_backend("UCX", {"ucx_devices": ucx_devices} if ucx_devices else {})
        agent.create_backend("POSIX", dict(posix_params or {}))

        # This node's CPU pool: where peers write the blocks it reads.
        agent.register_memory([(self._cpu_ptr, self._cpu_bytes, 0, "cpu")], "DRAM",
                              backends=["UCX"])
        # This node's SSD files: what it serves and stores, bypassing the page
        # cache whenever FlexKV's own engine does (use_direct_io).
        paths = [p for ps in self._files.values() for p in ps]
        self.direct_align = probe_direct_align(paths[0]) if paths else _DIRECT_IO_ALIGN
        self.direct_io = use_direct_io(self.block_bytes, self.direct_align)
        flags = os.O_RDWR | (os.O_DIRECT if self.direct_io else 0)
        self._fds: Dict[str, int] = {}
        for paths in self._files.values():
            for path in paths:
                if path not in self._fds:
                    self._fds[path] = os.open(path, flags)
        # Blocks each file holds: a block past them must fail, not read short.
        self._file_size = {path: os.fstat(fd).st_size for path, fd in self._fds.items()}
        self._file_blocks = {path: size // self.block_bytes for path, size in self._file_size.items()}
        # Blocks that are not multiples of the direct-I/O alignment (a 4 KiB
        # device) are written through the page cache, like the engine writes
        # them, and buffered reads of them crawl (~2 GB/s however many run at
        # once). Served reads instead read the 4 KiB-aligned span around each
        # block with O_DIRECT, which writes the span's dirty pages back first,
        # so they see what the buffered writers wrote.
        self.direct_read = (not self.direct_io and bool(self._fds)
                            and os.getenv("FLEXKV_NIXL_SSD_DIRECT_READ", "1") != "0")
        self._dfds: Dict[str, int] = {}
        if self.direct_read:
            self._dfds = {path: os.open(path, os.O_RDONLY | os.O_DIRECT) for path in self._fds}
        self.slot_bytes = (_round_up(self.block_bytes, _DIRECT_IO_ALIGN) + _DIRECT_IO_ALIGN
                           if self.direct_read else self.block_bytes)
        files = [(0, 0, fd, path) for path, fd in self._fds.items()]
        files += [(0, 0, fd, f"{path}#direct") for path, fd in self._dfds.items()]
        if files:
            agent.register_memory(files, "FILE", backends=["POSIX"])
        # Staging: storage reads land here, UCX writes leave from here.
        self._staging = [_Staging(num_chunks, self.chunk_blocks * self.slot_bytes)
                         for _ in range(num_servers)]
        for st in self._staging:
            agent.register_memory([(st.base, st.count * st.chunk_bytes, 0, "staging")], "DRAM",
                                  backends=["UCX", "POSIX"])

        self._waiters: Dict[str, List[Any]] = {}  # request id -> [Event, error or None]
        self._lock = threading.Lock()
        self._connected: set = set()
        self._contacts: Dict[str, Tuple[str, int]] = {}
        self._down_until: Dict[str, float] = {}   # peer -> monotonic time of the next reconnect
        # Served requests in flight per peer, and peers whose broken connection
        # is to be rebuilt once none is: NIXL must not remove an agent under
        # its transfers.
        self._serving: Dict[str, int] = {}
        self._rebuild: set = set()
        self.retry_s = float(os.getenv("FLEXKV_NIXL_SSD_RETRY_S", "") or 10)
        # Where peers fetch this agent's metadata (sent with every request).
        self.contact = (_default_ip(), self.port)
        self._requests: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue()
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._dispatch, name=f"{name}-notif", daemon=True)]
        self._threads += [threading.Thread(target=self._serve_loop, args=(i,),
                                           name=f"{name}-serve{i}", daemon=True)
                          for i in range(num_servers)]
        for t in self._threads:
            t.start()
        flexkv_logger.info(
            f"[peer-ssd-nixl] endpoint {name} on port {self.port}: CPU pool {self._cpu_bytes >> 20} MB, "
            f"{len(self._fds)} SSD files, block {self.block_bytes} B, chunk {self.chunk_blocks} blocks "
            f"x {num_chunks} per server x {num_servers} servers, ucx_devices={ucx_devices or 'auto'}, "
            f"ssd_io={'direct' if self.direct_io else 'buffered (block not direct-I/O aligned, like the local writer)'}"
            f" (align {self.direct_align})"
            f"{', aligned direct reads' if self.direct_read else ''}")

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join()
        for fd in list(self._fds.values()) + list(self._dfds.values()):
            try:
                os.close(fd)
            except OSError:
                pass

    # -- addressing -------------------------------------------------------
    def ssd_location(self, block: int) -> Tuple[int, int]:
        """(fd, byte offset) of one of this node's SSD blocks."""
        path, offset = ssd_block_location(self._files, block, self.block_bytes)
        if block < 0 or offset // self.block_bytes >= self._file_blocks[path]:
            raise ValueError(f"SSD block {block} is out of range")
        return self._fds[path], offset

    def read_span(self, block: int) -> Tuple[int, int, int, int]:
        """(fd, file offset, length, offset of the block in it) a served read
        of one block reads into a staging slot: the block itself, or with
        `direct_read` the 4 KiB-aligned span around it."""
        fd, offset = self.ssd_location(block)
        if not self.direct_read:
            return fd, offset, self.block_bytes, 0
        path, _ = ssd_block_location(self._files, block, self.block_bytes)
        lo = offset - offset % _DIRECT_IO_ALIGN
        hi = _round_up(offset + self.block_bytes, _DIRECT_IO_ALIGN)
        if hi > self._file_size[path]:  # the file's tail: no full aligned page
            return fd, offset, self.block_bytes, 0
        return self._dfds[path], lo, hi - lo, offset - lo

    # -- reader side ------------------------------------------------------
    def connect(self, peer: str, ip: str, port: int, timeout_s: float) -> None:
        with self._lock:
            if peer in self._connected:
                if self.agent.check_remote_metadata(peer):
                    return
                # NIXL lost the peer's metadata: connect afresh instead of
                # failing every send.
                self._connected.discard(peer)
            self._contacts[peer] = (ip, int(port))
            wait = self._down_until.get(peer, 0.0) - time.monotonic()
        if wait > 0:
            # Recently dropped: fail at once instead of making every prefetch
            # wait out the metadata timeout of a peer that may still be down.
            raise PeerUnavailable(f"[peer-ssd-nixl] {peer} was dropped; reconnecting in {wait:.0f}s")
        self.agent.send_local_metadata(ip, port)
        deadline = time.monotonic() + timeout_s
        fetched_at = None
        resend_s = _METADATA_RESEND_S
        while not self.agent.check_remote_metadata(peer):
            now = time.monotonic()
            if now > deadline:
                self.drop(peer, "no metadata")
                raise TimeoutError(f"[peer-ssd-nixl] no metadata from {peer} at {ip}:{port}")
            if fetched_at is None or now - fetched_at >= resend_s:
                if fetched_at is not None:
                    self.agent.send_local_metadata(ip, port)
                    resend_s = min(2 * resend_s, _METADATA_RESEND_MAX_S)
                self.agent.fetch_remote_metadata(peer, ip, port)
                fetched_at = now
            time.sleep(0.01)
        with self._lock:
            self._connected.add(peer)
            self._down_until.pop(peer, None)
        flexkv_logger.info(f"[peer-ssd-nixl] {self.name} connected to {peer} ({ip}:{port})")

    def backing_off(self, peer: str) -> bool:
        with self._lock:
            return self._down_until.get(peer, 0.0) > time.monotonic()

    def drop(self, peer: str, why: str, broken: bool = False) -> None:
        """Back off from ``peer``; the next `connect` after `retry_s` tries it
        again. A ``broken`` connection (a send to the peer failed: UCX keeps a
        failed endpoint and fails every later send on it) is rebuilt: the
        peer's metadata is removed, once no transfer of a served request still
        uses it, and fetched afresh by that `connect`. A timeout keeps the
        connection: the peer may just be slow, and removing an agent while UCX
        may still complete a send to it crashes UCX (libucp segfaults)."""
        with self._lock:
            self._connected.discard(peer)
            self._down_until[peer] = time.monotonic() + self.retry_s
        if broken:
            self._rebuild_connection(peer)
        flexkv_logger.warning(f"[peer-ssd-nixl] {self.name} dropped {peer} ({why}); "
                              f"retrying after {self.retry_s:.0f}s")

    def _rebuild_connection(self, peer: str) -> None:
        """Remove ``peer``'s metadata now, or once the requests of it this node
        is serving are done; it is fetched again on the next use."""
        with self._lock:
            if self._serving.get(peer, 0) > 0:
                self._rebuild.add(peer)
                return
            self._rebuild.discard(peer)
        try:
            self.agent.remove_remote_agent(peer)
        except Exception as e:  # noqa: BLE001 - best effort, may already be gone
            flexkv_logger.debug(f"[peer-ssd-nixl] removing {peer}: {e!r}")

    def read(self, peer: str, src_blocks: Sequence[int], dst_blocks: Sequence[int],
             timeout_s: float, write_window_s: Optional[float] = None) -> None:
        """Have ``peer`` write its SSD blocks ``src_blocks`` into this node's
        CPU blocks ``dst_blocks``. Raises on error or timeout; the destination
        slots then hold undefined bytes.

        The caller recycles the slots once this raises, so the peer must not
        write into them later (a stalled peer would otherwise serve the queued
        request after the timeout and overwrite whatever reused the slots): the
        request carries a wall-clock deadline (``write_window_s``, by default
        the timeout minus a margin) after which the peer posts no more writes.
        The nodes' clocks must agree to well within that margin."""
        self._request(peer, "R", src_blocks, dst_blocks, timeout_s, write_window_s)

    def write(self, peer: str, src_blocks: Sequence[int], dst_blocks: Sequence[int],
              timeout_s: float, write_window_s: Optional[float] = None, *,
              index_id: str = "", pool: str = "", hashes: Sequence[int] = ()) -> None:
        """UnconfirmedWrite means neither the source nor destination can be reused."""
        fields = dict(index_id=index_id, pool=pool, hashes=[int(h) for h in hashes])
        self._request(peer, "W", src_blocks, dst_blocks, timeout_s, write_window_s, fields)

    def _request(self, peer: str, op: str, src_blocks: Sequence[int], dst_blocks: Sequence[int],
                 timeout_s: float, write_window_s: Optional[float],
                 fields: Optional[dict] = None) -> None:
        if len(src_blocks) != len(dst_blocks):
            raise ValueError("src and dst block lists differ in length")
        if len(src_blocks) == 0:
            return
        if write_window_s is None:
            write_window_s = timeout_s - min(5.0, timeout_s / 3)
        rid = uuid.uuid4().hex[:16]
        waiter = [threading.Event(), None]
        body = {"id": rid, "op": op, "base": self._cpu_ptr, "block": self.block_bytes,
                "ip": self.contact[0], "port": self.contact[1],
                "expires": time.time() + write_window_s,
                "src": [int(b) for b in src_blocks], "dst": [int(b) for b in dst_blocks]}
        if fields:
            body.update(fields)
        payload = _REQ + json.dumps(body).encode()
        with self._lock:
            self._waiters[rid] = waiter
        try:
            try:
                self.agent.send_notif(peer, payload)
            except Exception as e:  # noqa: BLE001
                self.drop(peer, repr(e), broken=True)
                raise
            if not waiter[0].wait(timeout_s):
                self.drop(peer, f"no answer in {timeout_s:.0f}s")
                raise TimeoutError(
                    f"[peer-ssd-nixl] {peer} did not answer a {len(src_blocks)}-block "
                    f"{'read' if op == 'R' else 'write'} in {timeout_s:.0f}s")
        except Exception as e:
            if op == "W":
                raise UnconfirmedWrite(str(e)) from e
            raise
        finally:
            with self._lock:
                self._waiters.pop(rid, None)
        if waiter[1] is not None:
            raise RuntimeError(f"[peer-ssd-nixl] {peer} failed the "
                               f"{'read' if op == 'R' else 'write'}: {waiter[1]}")

    # -- notification routing ----------------------------------------------
    def _dispatch(self) -> None:
        while not self._stop.is_set():
            try:
                notifs = self.agent.get_new_notifs()
            except Exception as e:  # noqa: BLE001 - keep serving
                flexkv_logger.error(f"[peer-ssd-nixl] get_new_notifs failed: {e}")
                time.sleep(0.01)
                continue
            if not notifs:
                time.sleep(_IDLE_SLEEP_S)
                continue
            for sender, msgs in notifs.items():
                for msg in msgs:
                    kind = bytes(msg[:2])
                    if kind == _REQ:
                        self._requests.put((sender, json.loads(bytes(msg[2:]))))
                    elif kind in (_OK, _ERR):
                        rid, _, err = bytes(msg[2:]).decode(errors="replace").partition(":")
                        with self._lock:
                            waiter = self._waiters.get(rid)
                        if waiter is not None:
                            waiter[1] = err if kind == _ERR else None
                            waiter[0].set()

    # -- server side -------------------------------------------------------
    def _serve_loop(self, index: int) -> None:
        staging = self._staging[index]
        while not self._stop.is_set():
            try:
                sender, req = self._requests.get(timeout=0.1)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            writing = req.get("op", "R") == "W"
            with self._lock:
                self._serving[sender] = self._serving.get(sender, 0) + 1
            try:
                self._serve_one(sender, req, staging, t0, writing)
            finally:
                with self._lock:
                    self._serving[sender] -= 1
                    rebuild = self._serving[sender] == 0 and sender in self._rebuild
                if rebuild:
                    self._rebuild_connection(sender)

    def _serve_one(self, sender: str, req: Dict[str, Any], staging: _Staging, t0: float,
                   writing: bool) -> None:
        if not self._sender_metadata(sender, req):
            flexkv_logger.error(f"[peer-ssd-nixl] no metadata of {sender}: cannot serve or answer it")
            return
        try:
            if writing:
                self._serve_write(sender, req, staging)
            else:
                self._serve(sender, req, staging)
            reply = _OK + req["id"].encode()
            flexkv_logger.info(
                "[FlexKV-IO] operation=%s act=complete status=ok to=%s blocks=%d "
                "bytes=%d time_ms=%.1f",
                "peer_ssd_store" if writing else "peer_ssd_serve", sender, len(req["src"]),
                len(req["src"]) * self.block_bytes, (time.perf_counter() - t0) * 1e3)
        except Exception as e:  # noqa: BLE001 - the reader learns why
            flexkv_logger.error(f"[peer-ssd-nixl] serving {sender} failed: {e!r}")
            reply = _ERR + f"{req.get('id', '')}:{e!r}".encode()
            if type(e).__module__.startswith("nixl"):
                # The connection to the sender broke: rebuild it before the next
                # request of it, once this thread and the others are done with it.
                with self._lock:
                    self._rebuild.add(sender)
        try:
            self.agent.send_notif(sender, reply)
        except Exception as e:  # noqa: BLE001
            flexkv_logger.error(f"[peer-ssd-nixl] cannot answer {sender}: {e!r}")

    def _sender_metadata(self, sender: str, req: Dict[str, Any]) -> bool:
        """Whether this agent holds ``sender``'s metadata, which it needs to
        move the sender's blocks and to answer it. It can still be in flight
        (sent right before the request) or have been dropped on this side;
        then fetch it from the contact the request carries."""
        if self.agent.check_remote_metadata(sender):
            return True
        ip, port = req.get("ip"), req.get("port")
        if ip and port:
            try:
                self.agent.fetch_remote_metadata(sender, ip, int(port))
            except Exception as e:  # noqa: BLE001
                flexkv_logger.debug(f"[peer-ssd-nixl] fetching {sender}'s metadata: {e!r}")
        deadline = time.monotonic() + _SENDER_METADATA_WAIT_S
        while not self.agent.check_remote_metadata(sender):
            if time.monotonic() > deadline:
                return False
            time.sleep(0.005)
        return True

    def _post(self, op: str, local: List[Tuple[int, int, int]], remote: List[Tuple[int, int, int]],
              remote_type: str, remote_agent: str) -> Any:
        ldescs = self.agent.get_xfer_descs(local, "DRAM")
        rdescs = self.agent.get_xfer_descs(remote, remote_type)
        handle = self.agent.initialize_xfer(op, ldescs, rdescs, remote_agent)
        state = self.agent.transfer(handle)
        if state == "ERR":
            self.agent.release_xfer_handle(handle)
            raise RuntimeError(f"NIXL {op} to {remote_agent} failed to start")
        return handle

    def _done(self, handle: Any) -> bool:
        state = self.agent.check_xfer_state(handle)
        if state == "ERR":
            self.agent.release_xfer_handle(handle)
            raise _TransferFailed("NIXL transfer failed")
        if state == "DONE":
            self.agent.release_xfer_handle(handle)
            return True
        return False

    def _serve(self, sender: str, req: Dict[str, Any], staging: _Staging) -> None:
        """Storage read of chunk k+1 overlaps the network write of chunk k;
        each chunk owns its staging buffer until its write completed."""
        if int(req["block"]) != self.block_bytes:
            raise ValueError(f"block size {req['block']} != this node's {self.block_bytes}")
        src, dst, base = req["src"], req["dst"], int(req["base"])
        expires = float(req.get("expires", float("inf")))
        if time.time() > expires:
            raise TimeoutError("request expired before it was served")
        chunks = [(i, min(i + self.chunk_blocks, len(src))) for i in range(0, len(src), self.chunk_blocks)]
        free = deque(range(staging.count))
        reads: deque = deque()   # (chunk, buffer, handle)
        writes: deque = deque()
        nxt = done = 0
        bb, sb = self.block_bytes, self.slot_bytes
        spans = [self.read_span(b) for b in src]  # range check before any I/O
        while done < len(chunks):
            while free and nxt < len(chunks):
                buf = free.popleft()
                lo, hi = chunks[nxt]
                local = [(staging.ptr(buf) + j * sb, spans[lo + j][2], 0) for j in range(hi - lo)]
                files = [(off, n, fd) for fd, off, n, _ in spans[lo:hi]]
                reads.append((nxt, buf, self._post("READ", local, files, "FILE", self.name)))
                nxt += 1
            progressed = False
            if reads and self._done(reads[0][2]):
                if time.time() > expires:
                    # The reader has given up and may have reused the slots.
                    for _, _, h in list(reads)[1:] + list(writes):  # reads[0] is released
                        while not self._done(h):
                            time.sleep(_IDLE_SLEEP_S)
                    raise TimeoutError("request expired before it was served")
                c, buf, _ = reads.popleft()
                lo, hi = chunks[c]
                local = [(staging.ptr(buf) + j * sb + spans[lo + j][3], bb, 0) for j in range(hi - lo)]
                remote = [(base + int(d) * bb, bb, 0) for d in dst[lo:hi]]
                writes.append((c, buf, self._post("WRITE", local, remote, "DRAM", sender)))
                progressed = True
            if writes and self._done(writes[0][2]):
                _, buf, _ = writes.popleft()
                free.append(buf)
                done += 1
                progressed = True
            if not progressed:
                time.sleep(_IDLE_SLEEP_S)


    def _serve_write(self, sender: str, req: Dict[str, Any], staging: _Staging) -> None:
        src, dst = req["src"], req["dst"]
        if (int(req["block"]) != self.block_bytes or not src or len(src) != len(dst)
                or any(type(b) is not int or b < 0 for b in src + dst)):
            raise ValueError("Invalid peer write size")
        if time.time() > float(req.get("expires", float("inf"))):
            raise TimeoutError("write request expired before it was served")
        files = [self.ssd_location(b) for b in dst]
        if self._write_guard is None:
            if req.get("index_id"):
                raise ValueError("Endpoint cannot validate SSD allocations")
            return self._write_chunks(sender, req, staging, files)
        with self._write_guard(req):
            self._write_chunks(sender, req, staging, files)

    def _write_chunks(self, sender, req, staging, files_of) -> None:
        src, base = req["src"], int(req["base"])
        expires = float(req.get("expires", float("inf")))
        chunks = [(i, min(i + self.chunk_blocks, len(src))) for i in range(0, len(src), self.chunk_blocks)]
        free = deque(range(staging.count))
        nets: deque = deque()    # (chunk, buffer, handle)
        disks: deque = deque()
        nxt = done = 0
        bb, sb = self.block_bytes, self.slot_bytes

        def finished(pending):
            try:
                return self._done(pending[0][2])
            except _TransferFailed:
                pending.popleft()
                raise

        try:
            while done < len(chunks):
                while free and nxt < len(chunks):
                    if time.time() > expires:
                        raise TimeoutError("peer write expired")
                    buf = free.popleft()
                    lo, hi = chunks[nxt]
                    local = [(staging.ptr(buf) + j * sb, bb, 0) for j in range(hi - lo)]
                    remote = [(base + int(b) * bb, bb, 0) for b in src[lo:hi]]
                    nets.append((nxt, buf, self._post("READ", local, remote, "DRAM", sender)))
                    nxt += 1
                progressed = False
                if nets and finished(nets):
                    c, buf, _ = nets.popleft()
                    if time.time() > expires:
                        raise TimeoutError("peer write expired")
                    lo, hi = chunks[c]
                    local = [(staging.ptr(buf) + j * sb, bb, 0) for j in range(hi - lo)]
                    files = [(off, bb, fd) for fd, off in files_of[lo:hi]]
                    disks.append((c, buf, self._post("WRITE", local, files, "FILE", self.name)))
                    progressed = True
                if disks and finished(disks):
                    _, buf, _ = disks.popleft()
                    free.append(buf)
                    done += 1
                    progressed = True
                if not progressed:
                    time.sleep(_IDLE_SLEEP_S)
        finally:
            # Even on an error, finish every submitted operation before answering or reusing staging.
            for pending in (nets, disks):
                while pending:
                    try:
                        if finished(pending):
                            pending.popleft()
                        else:
                            time.sleep(_IDLE_SLEEP_S)
                    except _TransferFailed:
                        continue
                    except Exception as exc:
                        flexkv_logger.error(f"[peer-ssd-nixl] cannot confirm transfer completion: {exc!r}")
                        time.sleep(1)


class NixlRemoteSSDReader:
    """`RemoteSSDReader` of a PEERSSD2H worker over :class:`NixlSSDEndpoint`.
    Whole blocks only (PEERSSD2H ops are never layer-sliced).

    The endpoint is built in a background thread: registering the CPU pool
    with UCX pins it for CUDA too, which takes minutes while the TE's GPU
    workers pin the same pool and the model loads, and FlexKV must not wait
    for that. Until it is up this node neither serves nor reads (a read waits
    up to the timeout, then fails and the prefetch misses); its contact file
    appears only once it serves."""

    def __init__(self, worker: Any, pool_id: PoolId):
        from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
        import radixshmem

        self._worker = worker
        self._pool = "swa" if pool_id is PoolId.SWA else "full"
        self._timeout = float(os.getenv("FLEXKV_NIXL_SSD_TIMEOUT_S", "") or 30)
        self._dir = GLOBAL_CONFIG_FROM_ENV.peer_ssd_manifest_dir
        if not self._dir:
            raise RuntimeError("the NIXL SSD reader needs FLEXKV_PEER_SSD_MANIFEST_DIR to find peers")
        self._client = radixshmem.RadixClient(worker.ssd_server_name)
        self.node = self._client.info.node_name or f"rank{self._client.info.rank}"
        self._node_names: Dict[int, str] = {}
        self.endpoint: Optional[NixlSSDEndpoint] = None
        self._ready = threading.Event()
        self._not_ready_logged = -_NOT_READY_LOG_EVERY_S
        self._error: Optional[BaseException] = None
        threading.Thread(target=self._start, name=f"nixl-ssd-{self._pool}-init", daemon=True).start()

    def _start(self) -> None:
        cpu = self._worker.cpu_blocks
        # With FLEXKV_DP_DIRECT every DP rank's TE serves the node's shared SSD
        # files: ports base + 2k (FULL) and + 1 (SWA) for local rank k.
        rank = _env_int("FLEXKV_LOCAL_DP_RANK", 0)
        port = (_env_int("FLEXKV_NIXL_SSD_PORT", 5600) + 2 * rank
                + (1 if self._pool == "swa" else 0))
        t0 = time.monotonic()
        try:
            # One agent name per process: a peer still holding a restarted node's
            # old metadata would otherwise serve it over the dead connection.
            self.endpoint = NixlSSDEndpoint(
                f"flexkv-ssd-{self.node}-{self._pool}@{os.getpid()}.{time.time_ns()}",
                port=port,
                cpu_ptr=int(cpu.data_ptr()),
                cpu_bytes=int(cpu.numel() * cpu.element_size()),
                block_bytes=int(self._worker.block_stride_in_bytes),
                ssd_files=self._worker.ssd_files,
                write_guard=self._guard_write,
                ucx_devices=os.getenv("FLEXKV_NIXL_UCX_DEVICES", ""),
                posix_params={"use_uring": os.getenv("FLEXKV_NIXL_POSIX_URING", "true")},
            )
            os.makedirs(self._dir, exist_ok=True)
            path = os.path.join(self._dir, f"{self.node}.nixl-{self._pool}"
                                f"{f'.{rank}' if rank else ''}.json")
            with open(f"{path}.tmp", "w") as f:
                json.dump({"agent": self.endpoint.name, "ip": _default_ip(), "port": port, "write_version": 2}, f)
            os.replace(f"{path}.tmp", path)
            flexkv_logger.info(f"[peer-ssd-nixl] {self.endpoint.name} serving after "
                               f"{time.monotonic() - t0:.1f}s; contact {path}")
        except BaseException as e:  # noqa: BLE001 - reported by every read
            self._error = e
            flexkv_logger.error(f"[peer-ssd-nixl] endpoint start failed: {e!r}")
        finally:
            self._ready.set()

    def close(self) -> None:
        self._ready.wait()
        if self.endpoint is not None:
            self.endpoint.close()
        self._client.close()

    @contextlib.contextmanager
    def _guard_write(self, req):
        from radixshmem import ComponentType
        from radixshmem.persist import WriterLock

        pages = self._worker.ssd_pages_per_slot
        dst, hashes = req["dst"], req.get("hashes", [])
        if (req.get("pool") != self._pool or not req.get("index_id")
                or pages <= 0 or not dst or len(hashes) * pages != len(dst)
                or any(type(h) is not int or not 0 < h < 2**64 for h in hashes)):
            raise ValueError("Invalid SSD pool, allocation or prefix hashes")
        slots = [b // pages for b in dst[::pages]]
        if (len(set(slots)) != len(slots)
                or any(b != slots[i // pages] * pages + i % pages for i, b in enumerate(dst))):
            raise ValueError("Expected complete, distinct SSD slots")
        storage = self._worker._ssd_storage
        info = self._client.info
        if info.index_id != req["index_id"]:
            info = self._client.status()
        name = info.index_name
        kind = ComponentType.SWA if self._pool == "swa" else ComponentType.FULL
        with contextlib.ExitStack() as stack:
            if storage is not None:
                marker = stack.enter_context(open(storage.marker, "rb"))
                fcntl.flock(marker, fcntl.LOCK_SH)
            fence = WriterLock(name if info.persist_enabled else name + ".peer")
            try:
                # reset() locks the region itself. The separate writer fence survives region replacement.
                leaf = name.lstrip("/")
                path = os.path.join(info.hugepage_path, leaf) if info.hugepage_path else ""
                region = stack.enter_context(open(path if os.path.exists(path) else "/dev/shm/" + leaf, "rb"))
                fcntl.flock(region, fcntl.LOCK_SH)
                now = self._client.status()
                if (now.mode != "ready" or now.data_plane or now.index_name != name
                        or now.index_id != req["index_id"] or now.persist_enabled != info.persist_enabled):
                    raise RuntimeError("Stale SSD allocation")
                if now.persist_enabled and (storage is None or now.geometry["storage_id"] != storage.storage_id
                                            or now.geometry["slot_meta_path"] != storage.meta_path):
                    raise RuntimeError("Wrong SSD storage")
                count = now.geometry["pools"][self._pool]["num_slots"]
                if any(slot < 0 or slot >= count for slot in slots):
                    raise ValueError("SSD slot outside the index pool")
                meta = storage.check() if storage is not None else None
                if meta is not None:
                    for slot in slots:
                        meta.invalidate(kind, slot)
                yield
                if meta is not None:
                    for slot, h in zip(slots, hashes):
                        meta.publish(kind, slot, h)
            finally:
                del fence

    def _peer(self, rank: int, writing: bool = False) -> Tuple[str, str, int]:
        if rank not in self._node_names:
            for rec in self._client.nodes():
                if int(rec.get("rank", -1)) >= 0:
                    self._node_names[int(rec["rank"])] = str(rec.get("node_name", ""))
        node = self._node_names.get(rank)
        if not node:
            raise RuntimeError(f"[peer-ssd-nixl] no SSD index node has rank {rank}")
        # One contact per serving TE of the node (several with FLEXKV_DP_DIRECT);
        # start at a different one per local rank and skip those backing off.
        contacts = []
        for path in sorted(glob.glob(os.path.join(self._dir, f"{node}.nixl-{self._pool}.json"))
                           + glob.glob(os.path.join(self._dir, f"{node}.nixl-{self._pool}.*.json"))):
            try:
                with open(path) as f:
                    c = json.load(f)
            except (FileNotFoundError, ValueError):
                continue
            if writing and c.get("write_version") != 2:
                continue
            contacts.append((c["agent"], c["ip"], int(c["port"])))
        if not contacts:
            raise PeerUnavailable(f"[peer-ssd-nixl] {node} does not serve its SSD yet")
        first = _env_int("FLEXKV_LOCAL_DP_RANK", 0) % len(contacts)
        contacts = contacts[first:] + contacts[:first]
        return next((c for c in contacts if not self.endpoint.backing_off(c[0])), contacts[0])

    def read(self, peer_rank: int, pool_id: PoolId, src_ssd_blocks: torch.Tensor,
             dst_cpu_blocks: torch.Tensor, layer_id: int, layer_end: int) -> None:
        if layer_id != 0 or layer_end < self._worker.num_layers:
            raise ValueError("the NIXL SSD reader moves whole blocks only")
        agent, ip, port = self._ready_peer(int(peer_rank))
        with _peer_errors_expected(agent):
            self.endpoint.read(agent, src_ssd_blocks.tolist(), dst_cpu_blocks.tolist(), self._timeout)

    def write_bound(self, peer_rank: int, pool_id: PoolId, src_cpu_blocks: torch.Tensor,
                    dst_ssd_blocks: torch.Tensor, index_id: str, hashes: Sequence[int]) -> None:
        if not index_id or hashes is None or pool_id is not self._worker.pool_id:
            raise ValueError("Missing SSD allocation identity or wrong pool")
        agent, _, _ = self._ready_peer(int(peer_rank), writing=True)
        with _peer_errors_expected(agent):
            self.endpoint.write(agent, src_cpu_blocks.tolist(), dst_ssd_blocks.tolist(), self._timeout,
                                index_id=index_id, pool=self._pool, hashes=hashes)

    def _ready_peer(self, peer_rank: int, writing: bool = False) -> Tuple[str, str, int]:
        if not self._ready.is_set():
            # Fail at once: a request waiting here would only delay its miss.
            now = time.monotonic()
            if now - self._not_ready_logged >= _NOT_READY_LOG_EVERY_S:
                self._not_ready_logged = now
                flexkv_logger.warning(
                    "[peer-ssd-nixl] this node's NIXL endpoint is still starting; "
                    "peer SSD reads and writes fail until it serves")
            raise PeerUnavailable("[peer-ssd-nixl] this node's NIXL endpoint is still starting")
        if self._error is not None:
            raise RuntimeError(f"[peer-ssd-nixl] endpoint unavailable: {self._error!r}")
        agent, ip, port = self._peer(peer_rank, writing)
        self.endpoint.connect(agent, ip, port, self._timeout)
        return agent, ip, port


def make_reader(worker: Any, pool_id: PoolId) -> NixlRemoteSSDReader:
    """``FLEXKV_REMOTE_SSD_READER=flexkv.transfer.workers.peer_ssd_nixl:make_reader``."""
    return NixlRemoteSSDReader(worker, pool_id)
