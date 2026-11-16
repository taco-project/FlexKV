import unittest
from types import SimpleNamespace as NS
from flexkv.integration.sglang.l2_runtime import steady_slots as probe


class Tensor:
    dtype = "torch.int64"
    ndim = 1

    def __init__(self, data, device="cuda", storage=1, offset=0):
        self.data = list(data)
        self.device = NS(type=device)
        self.identity = storage
        self.offset = offset
        self._version = 0

    def numel(self):
        return len(self.data)

    def storage_offset(self):
        return self.offset

    def untyped_storage(self):
        return NS(_cdata=self.identity)

    def stride(self):
        return (1,)

    def __getitem__(self, key):
        return self.data[key]


class Event:
    def __init__(self, done=False):
        self.done = done

    def query(self):
        return self.done


def snapshot(done=True):
    source = Tensor([9, 2, 7, 4])
    cpu = Tensor([9, 2, 7, 4], device="cpu", storage=2)
    event = Event(done)
    value = probe.PageSnapshot(source, cpu, event)
    value.recorded = True
    return value


class Tests(unittest.TestCase):
    def test_ready_owned_permutation_and_sliced_range(self):
        s = snapshot()
        view = Tensor([2, 7, 4], offset=1)
        self.assertEqual(s.read(view, 2), [2, 7])
        self.assertEqual(s.read(s.source, 4), [9, 2, 7, 4])

    def test_pending_and_not_recorded_events_never_publish(self):
        s = snapshot(False)
        self.assertIsNone(s.read(s.source, 4))
        s.event.done = True
        s.recorded = False
        self.assertIsNone(s.read(s.source, 4))
        s.recorded = True
        self.assertEqual(s.read(s.source, 4), [9, 2, 7, 4])

    def test_gpu_cpu_mutation_and_unknown_clocks_fall_back(self):
        for target in ["source", "cpu"]:
            s = snapshot()
            getattr(s, target)._version += 1
            self.assertIsNone(s.read(s.source, 4))
        s = snapshot()
        s.source._version = None
        self.assertIsNone(s.read(s.source, 4))

    def test_replaced_snapshot_objects_cannot_reuse_a_clock_or_storage_identity(self):
        s = snapshot()
        s.cpu = Tensor([1, 1, 1, 1], device="cpu", storage=2)
        self.assertIsNone(s.read(s.source, 4))
        s = snapshot()
        s.source = Tensor([1, 1, 1, 1], storage=1)
        self.assertIsNone(s.read(s.source, 4))

    def test_clone_reordered_storage_and_out_of_range_fall_back(self):
        s = snapshot()
        for value, count in [
            (Tensor([9, 2, 7, 4], storage=9), 4),
            (Tensor([4, 7, 2, 9], storage=3), 4),
            (Tensor([9, 2, 7, 4], offset=1), 4),
            (s.source, 5),
        ]:
            self.assertIsNone(s.read(value, count))

    def test_unexpected_layout_and_dtype_fall_back(self):
        s = snapshot()
        s.source.dtype = "torch.int32"
        self.assertIsNone(s.read(s.source, 4))
        s = snapshot()
        s.cpu.ndim = 2
        self.assertIsNone(s.read(s.source, 4))

    def test_pending_old_buffers_retained_until_event_finishes(self):
        r = probe.SnapshotRegistry()
        a = snapshot(False)
        r.publish(a)
        self.assertTrue(r.before_capture())
        self.assertEqual(r.retired, [a])
        self.assertIsNone(r.active)
        b = snapshot()
        r.publish(b)
        self.assertTrue(r.before_capture())
        self.assertEqual(r.retired, [a])
        a.event.done = True
        self.assertTrue(r.before_capture())
        self.assertEqual(r.retired, [])

    def test_bounded_pending_backpressure_retains_active_and_owners(self):
        r = probe.SnapshotRegistry(capacity=1)
        a = snapshot(False)
        r.publish(a)
        self.assertFalse(r.before_capture())
        self.assertIs(r.active, a)
        self.assertEqual(r.retired, [])
        self.assertEqual(r.skipped, 1)

    def test_query_error_retains_every_buffer(self):
        r = probe.SnapshotRegistry()
        a = snapshot(False)
        r.publish(a)
        r.before_capture()
        b = snapshot()
        r.publish(b)
        a.event.query = lambda: (_ for _ in ()).throw(RuntimeError("device failure"))
        with self.assertRaises(RuntimeError):
            r.before_capture()
        self.assertIs(r.active, b)
        self.assertEqual(r.retired, [a])

    def test_allocation_must_consume_exact_known_view(self):
        before = Tensor([9, 2, 7, 4])
        after = Tensor([7, 4], offset=2)
        self.assertTrue(probe.same_allocation_tail(before, after, 2))
        after._version = 1
        self.assertFalse(probe.same_allocation_tail(before, after, 2))
        after._version = 0
        after.offset = 1
        self.assertFalse(probe.same_allocation_tail(before, after, 2))

    def test_explicit_fence_keeps_owners_until_synchronization_finishes(self):
        r = probe.SnapshotRegistry()
        a = snapshot(False)
        r.publish(a)
        seen = []

        def sync():
            seen.append(r.active)
            a.event.done = True

        r.fence(sync)
        self.assertEqual(seen, [a])
        self.assertIsNone(r.active)

    def test_failed_fence_or_uncertain_submission_retains_owners(self):
        r = probe.SnapshotRegistry()
        a = snapshot(False)
        r.publish(a)
        with self.assertRaises(RuntimeError):
            r.fence(lambda: (_ for _ in ()).throw(RuntimeError("GPU fault")))
        self.assertIs(r.active, a)
        r.error = "unknown accepted copy"
        with self.assertRaises(RuntimeError):
            r.fence(lambda: None)
        self.assertIs(r.active, a)

    def test_idle_observer_includes_active_and_retired_metadata_copies(self):
        r = probe.SnapshotRegistry()
        a = snapshot(False)
        r.publish(a)
        r.before_capture()
        r.publish(snapshot(True))
        allocator = NS(full_attn_allocator=NS(_l2_page_snapshots=r), swa_attn_allocator=NS())
        self.assertEqual(probe.snapshot_status(allocator)["pending"], 1)
        a.event.done = True
        self.assertEqual(probe.snapshot_status(allocator)["pending"], 0)

    def test_cpu_receipt_allocation_failure_leaves_native_gpu_result_usable(self):
        import sys
        from unittest.mock import patch

        result = Tensor([1, 2, 3, 4])

        def oom(*args, **kwargs):
            raise MemoryError("CPU receipt allocation failure")

        with patch.dict(sys.modules, {"torch": NS(arange=oom, int64="torch.int64")}):
            self.assertFalse(probe.attach_receipt(result, ([], []), 256))
        self.assertEqual(result.data, [1, 2, 3, 4])
        self.assertFalse(hasattr(result, "_l2_cpu_slot_receipt"))


if __name__ == "__main__":
    unittest.main()
