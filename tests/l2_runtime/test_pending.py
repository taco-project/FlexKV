import unittest
from types import SimpleNamespace as NS
from flexkv.integration.sglang.l2_runtime import pending_observation as probe


def fixture(*, admit=2, policy="fcfs", enabled=True, fail=False, supported=True):

    class Cache:
        def __init__(self):
            self.observations = []
            self.formal = []

        def refresh_pending_prefix_metrics(self, queue):
            self.observations.append([r.rid for r in queue])
            for r in queue:
                r.pending_new_tokens = r.length - r.host_hit

    class Scheduler:
        def __init__(self):
            self.tree_cache = Cache()
            self.server_args = NS(schedule_policy=policy)
            self.waiting_queue = [NS(rid=i, length=102400, host_hit=97280, pending_new_tokens=None) for i in range(4)]

        def _get_new_batch_prefill_raw(self):
            if policy == "fcfs":
                self.tree_cache.refresh_pending_prefix_metrics(self.waiting_queue)
            if fail:
                raise RuntimeError("native admission failure")
            self.tree_cache.formal.extend(r.rid for r in self.waiting_queue[:admit])
            got = self.waiting_queue[:admit]
            self.waiting_queue = self.waiting_queue[admit:]
            return (got, "native-running-batch")

    probe.FLAG = NS(exists=lambda: enabled)
    if supported:
        probe.install_cache(NS(FlexKVHybridRadixCache=Cache))
    probe.install_scheduler(NS(Scheduler=Scheduler))
    return Scheduler()


class Tests(unittest.TestCase):
    def test_observation_matches_surviving_waiters_and_formal_admission_is_unchanged(self):
        s = fixture()
        (got, running) = s._get_new_batch_prefill_raw()
        self.assertEqual([r.rid for r in got], [0, 1])
        self.assertEqual(s.tree_cache.formal, [0, 1])
        self.assertEqual(running, "native-running-batch")
        self.assertEqual(s.tree_cache.observations, [[2, 3]])
        self.assertTrue(all(r.pending_new_tokens == 5120 for r in s.waiting_queue))

    def test_full_slots_and_no_admitted_batch_still_refresh_every_waiter(self):
        s = fixture(admit=0)
        s._get_new_batch_prefill_raw()
        self.assertEqual(s.tree_cache.observations, [[0, 1, 2, 3]])

    def test_all_admitted_produces_empty_pending_snapshot(self):
        s = fixture(admit=4)
        s._get_new_batch_prefill_raw()
        self.assertEqual(s.tree_cache.observations, [[]])
        self.assertEqual(s.waiting_queue, [])

    def test_native_exception_restores_scope_without_new_collectives(self):
        s = fixture(fail=True)
        with self.assertRaises(RuntimeError):
            s._get_new_batch_prefill_raw()
        self.assertFalse(s.tree_cache._l2_defer_pending_probe)
        self.assertEqual(s.tree_cache.observations, [])
        s.tree_cache.refresh_pending_prefix_metrics(s.waiting_queue)
        self.assertEqual(s.tree_cache.observations, [[0, 1, 2, 3]])

    def test_disabled_flag_preserves_pre_admission_observation(self):
        s = fixture(enabled=False)
        s._get_new_batch_prefill_raw()
        self.assertEqual(s.tree_cache.observations, [[0, 1, 2, 3]])

    def test_non_fcfs_policy_does_not_add_an_observation(self):
        s = fixture(policy="lpm")
        s._get_new_batch_prefill_raw()
        self.assertEqual(s.tree_cache.observations, [])

    def test_unknown_cache_keeps_original_timing(self):
        s = fixture(supported=False)
        s._get_new_batch_prefill_raw()
        self.assertEqual(s.tree_cache.observations, [[0, 1, 2, 3]])

    def test_direct_refresh_outside_admission_remains_available(self):
        s = fixture()
        s.tree_cache.refresh_pending_prefix_metrics(s.waiting_queue)
        self.assertEqual(s.tree_cache.observations, [[0, 1, 2, 3]])

    def test_next_admission_refreshes_new_surviving_queue(self):
        s = fixture(admit=1)
        for _ in range(3):
            s._get_new_batch_prefill_raw()
        self.assertEqual(s.tree_cache.observations, [[1, 2, 3], [2, 3], [3]])
        self.assertEqual(s.tree_cache.formal, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
