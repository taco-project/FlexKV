import queue
import sys
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import patch
from flexkv.integration.sglang import batch_enqueue as probe


class Owner:
    def __init__(self, fail_after=None, error=queue.Full):
        self.calls = []
        self.fail_after = fail_after
        self.error = error

    def submit(self, fn, pending):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise self.error("injected submit failure")
        value = Future()
        value.set_running_or_notify_cancel()
        self.calls.append((pending, value))
        return value


class Ledger:
    def __init__(self, leader=True, needs_sync=False, capacity=8):
        self.connector = NS(
            _sync_ctx=NS(
                is_sync_leader=leader,
                needs_sync=needs_sync,
                all_reduce_min=lambda value: value,
            )
        )
        self.owner = Owner()
        self.capacity = capacity
        self.error = None
        self.jobs = {}
        self.generation = 7
        self.enqueued = 0
        self.frames = []

    def submit(self, pending):
        return self.owner.submit(None, pending)

    def record_accepted(self, rid, future):
        self.jobs[rid] = future

    def _fanout(self, frame, channel):
        self.frames.append(frame.copy())
        return frame


def members(n=4):
    return [NS(store_key="source" + str(i)) for i in range(n)]


def scope():
    return patch.dict(
        sys.modules,
        {
            "flexkv.integration.sglang.comm": NS(
                FlexKVScatterChannel=NS(STORE_START="start")
            )
        },
    )


class Tests(unittest.TestCase):
    def call(self, value=None, values=None):
        value = value or Ledger()
        values = values or members()
        with scope():
            result = probe.enqueue_many(value, values)
        return (value, result)

    def test_each_original_put_keeps_its_future_and_source(self):
        owner, result = self.call()
        self.assertEqual(result, [v.store_key for (v, _) in owner.owner.calls])
        self.assertEqual(len(owner.frames), 1)
        self.assertEqual(owner.enqueued, 4)
        self.assertEqual(owner.batch_enqueue_receipts, 4)
        self.assertEqual(owner._unresolved_batch, [])
        self.assertTrue(
            all(
                owner.jobs[rid] is pair[1]
                for (rid, pair) in zip(result, owner.owner.calls, strict=False)
            )
        )

    def test_capacity_backpressure_accepts_only_prefix(self):
        value = Ledger(capacity=3)
        value.jobs["older"] = None
        owner, result = self.call(value)
        self.assertEqual(result, ["source0", "source1"])
        self.assertEqual(len(owner.jobs), 3)

    def test_queue_full_preserves_partial_acceptance_without_retries(self):
        value = Ledger()
        value.owner = Owner(2)
        owner, result = self.call(value)
        self.assertEqual(result, ["source0", "source1"])
        self.assertEqual(len(owner.owner.calls), 2)
        self.assertIsNone(owner.error)

    def test_zero_queue_capacity_keeps_every_source_in_caller(self):
        value = Ledger(capacity=0)
        owner, result = self.call(value)
        self.assertEqual(result, [])
        self.assertEqual(owner.owner.calls, [])

    def test_duplicate_and_preexisting_ids_reject_before_submission(self):
        for value, values in [(Ledger(), [members()[0]] * 2), (Ledger(), members())]:
            if len(values) == 4:
                value.jobs["source0"] = None
            with scope(), self.assertRaises(RuntimeError):
                probe.enqueue_many(value, values)
            self.assertEqual(value.owner.calls, [])

    def test_all_rank_preflight_rejection_submits_nothing(self):
        value = Ledger(needs_sync=True)
        value.connector._sync_ctx.all_reduce_min = lambda _: 0
        with scope(), self.assertRaises(RuntimeError):
            probe.enqueue_many(value, members())
        self.assertEqual(value.owner.calls, [])

    def test_unexpected_partial_submit_error_retains_all_owners(self):
        value = Ledger()
        value.owner = Owner(2, RuntimeError)
        values = members()
        with scope(), self.assertRaises(RuntimeError):
            probe.enqueue_many(value, values)
        self.assertIsNotNone(value.error)
        self.assertEqual(len(value._unresolved_batch), 4)
        self.assertIs(value._unresolved_batch[0]["pending"], values[0])
        self.assertIs(value._unresolved_batch[0]["future"], value.owner.calls[0][1])
        self.assertEqual(value.jobs, {})

    def test_uncertain_fanout_keeps_futures_and_source_receipts(self):
        value = Ledger()
        value._fanout = lambda *args: (_ for _ in ()).throw(
            RuntimeError("wire failure")
        )
        with scope(), self.assertRaises(RuntimeError):
            probe.enqueue_many(value, members())
        self.assertEqual(len(value._unresolved_batch), 4)
        self.assertEqual(value.jobs, {})

    def test_malformed_and_stale_manifests_fail_closed(self):
        for field, bad in [
            ("generation", 8),
            ("accepted", True),
            ("accepted", 5),
            ("ids", ["wrong"]),
            ("frame", "wrong"),
        ]:
            value = Ledger()
            value._fanout = lambda frame, channel, field=field, bad=bad: dict(
                frame, **{field: bad}
            )
            with scope(), self.assertRaises(RuntimeError):
                probe.enqueue_many(value, members())
            self.assertEqual(len(value._unresolved_batch), 4)
            self.assertEqual(value.jobs, {})

    def test_peer_commit_rejection_never_drops_source_receipts(self):
        value = Ledger(needs_sync=True)
        replies = iter([1, 0])
        value.connector._sync_ctx.all_reduce_min = lambda _: next(replies)
        with scope(), self.assertRaises(RuntimeError):
            probe.enqueue_many(value, members())
        self.assertEqual(value.jobs, {})
        self.assertEqual(len(value._unresolved_batch), 4)

    def test_followers_keep_replicated_receipts_without_futures(self):
        value = Ledger(leader=False, needs_sync=True)
        value._fanout = lambda frame, channel: dict(frame, accepted=3)
        owner, result = self.call(value)
        self.assertEqual(result, ["source0", "source1", "source2"])
        self.assertEqual(owner.jobs, dict.fromkeys(result))
        self.assertEqual(owner.owner.calls, [])

    def test_failed_batch_cannot_be_reentered_or_cleared_silently(self):
        value = Ledger()
        value._fanout = lambda *args: (_ for _ in ()).throw(
            RuntimeError("wire failure")
        )
        with scope(), self.assertRaises(RuntimeError):
            probe.enqueue_many(value, members())
        saved = value._unresolved_batch
        with scope(), self.assertRaises(RuntimeError):
            probe.enqueue_many(value, members())
        self.assertIs(value._unresolved_batch, saved)


if __name__ == "__main__":
    unittest.main()
