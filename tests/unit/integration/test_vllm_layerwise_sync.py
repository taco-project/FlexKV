"""vLLM worker side of layer-wise loads: the counter ring a forward waits on,
and the UDS hand-over of its eventfds to FlexKV's transfer worker."""
import os
import struct
import threading

import pytest

from flexkv.integration.vllm.layerwise_sync import (
    LayerwiseCounterPool, LayerwiseLoadMetadata)
from flexkv.transfer.layer_eventfd import receive_layer_eventfds


def _load(counter_id):
    return LayerwiseLoadMetadata(enabled=True, counter_id=counter_id, has_load=True)


class _FDs:
    def __init__(self, fail_reads=0):
        self.next_fd, self.reads, self.closed, self.fail_reads = 10, [], [], fail_reads

    def create(self):
        self.next_fd += 1
        return self.next_fd - 1

    def read(self, fd):
        self.reads.append(fd)
        if len(self.reads) <= self.fail_reads:
            raise TimeoutError("simulated")

    def pool(self, layers=("l0", "l1", "l2")):
        return LayerwiseCounterPool(layers, fd_factory=self.create, fd_reader=self.read,
                                    fd_closer=self.closed.append)


def test_each_layer_is_waited_once_and_the_last_releases_the_counter():
    fds = _FDs()
    pool = fds.pool()
    pool.bind(LayerwiseLoadMetadata(enabled=False))
    pool.wait("l0")
    pool.bind(LayerwiseLoadMetadata(enabled=True, counter_id=-1, has_load=False))
    pool.wait("l0")
    assert fds.reads == []
    for counter_id in (1, 0, 1):  # a fully consumed forward lets the ring advance
        pool.bind(_load(counter_id))
        for layer in ("l0", "l0", "l1", "l2", "l0"):
            pool.wait(layer)
    assert fds.reads == [13, 14, 15, 10, 11, 12, 13, 14, 15]
    with pytest.raises(ValueError, match="counter_id"):
        pool.bind(_load(9))
    pool.bind(_load(0))
    with pytest.raises(KeyError, match="unknown layer_name"):
        pool.wait("l9")
    owned = [fd for counter in pool.fds for fd in counter]
    pool.close()
    pool.close()
    assert fds.closed == owned


def test_a_failed_wait_poisons_the_pool():
    """Eventfds carry no generation, so a counter that missed a unit is unsafe."""
    fds = _FDs(fail_reads=1)
    pool = fds.pool(("l0",))
    pool.bind(_load(0))
    with pytest.raises(TimeoutError):
        pool.wait("l0")
    for metadata in (_load(0), LayerwiseLoadMetadata(enabled=True, has_load=False)):
        with pytest.raises(RuntimeError, match="prior wait failure"):
            pool.bind(metadata)
    assert fds.reads == [10]


def test_a_late_eventfd_signal_cannot_recover_an_incomplete_forward():
    pool = LayerwiseCounterPool(("l0", "l1"), num_counters=2)
    try:
        pool.bind(_load(0))
        os.write(pool.fds[0][0], struct.pack("Q", 1))
        pool.wait("l0")
        os.write(pool.fds[0][1], struct.pack("Q", 1))  # lands after the forward stopped
        with pytest.raises(RuntimeError, match="previous counter 0 finished"):
            pool.bind(_load(1))
    finally:
        pool.close()


def test_eventfds_reach_flexkvs_receiver_after_retries(tmp_path):
    path = str(tmp_path / "lw.sock")
    pool = LayerwiseCounterPool(("l0", "l1"), num_counters=3)
    # Starts before anything listens: the sender must retry until the worker binds.
    sender = threading.Thread(target=pool.send_to_worker, args=(path, 0, 1),
                              kwargs=dict(timeout_s=10, retry_interval_s=0.02))
    sender.start()
    try:
        table = receive_layer_eventfds(path, 1, 2, max_retries=50, retry_interval=0.1)
    finally:
        sender.join(10)
        pool.close()
    assert not sender.is_alive() and table.numel() == 3 * 1 * 2
    for fd in table.tolist():
        os.fstat(fd)  # each one a live descriptor received via SCM_RIGHTS
        os.close(fd)
