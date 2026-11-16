"""CPU protocol tests; collective integration is checked separately."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
import weakref


def fixture(rank=0, shared=None, wire_function=None):
    from flexkv.integration.sglang.l2_runtime import idle_store

    spec = importlib.util.spec_from_file_location(
        "flexkv.integration.sglang.l2_runtime._idle_test", idle_store.__file__
    )
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    shared = shared if shared is not None else {}
    parallel = NS(enable_dp_attention=False, pp_size=1, tp_size=4)
    sync = NS(pp_size=1, attn_tp_size=1, attn_cp_size=4, is_sync_leader=rank == 0)

    class Cache:
        def __init__(self):
            self.flexkv_connector = NS(_sync_ctx=sync)
            self._pending_store_copies = {}
            self.calls = 0

        def _launch_ready_store_copies(self):
            self.calls += 1

        def _fence_store_preparations(self):
            self._launch_ready_store_copies()

    value = Cache()
    probe.CACHE = weakref.ref(value)
    probe.install_cache(NS(FlexKVHybridRadixCache=Cache))

    class Receiver:
        tp_group = NS(rank=rank, ranks=list(range(4)))

        def _broadcast_reqs_across_ranks(self, reqs, local=None):
            if reqs is not None:
                reqs = [*reqs, *(local or [])]
            return module.broadcast_pyobj(reqs, rank, None, src=0)

        def recv_requests(self, reqs, skip=False):
            if skip:
                return []
            return self._broadcast_reqs_across_ranks(reqs)

    def wire(payload, *args, **kwargs):
        if rank == 0:
            shared["payload"] = payload
        return shared["payload"]

    module = NS(SchedulerRequestReceiver=Receiver, broadcast_pyobj=wire_function or wire, get_parallel=lambda: parallel)

    def transport(payload, enabled, pending, *args, **kwargs):
        answer = wire((probe.FRAME, payload, enabled, pending) if rank == 0 else None, *args, **kwargs)
        return probe.decode_frame(answer)

    probe.install_receiver(module, transport=transport if wire_function is None else None)
    return (probe, value, Receiver(), parallel, module, shared)


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def make(self, rank=0, shared=None, on=True):
        result = fixture(rank, shared)
        result[0].FLAG = Path(self.temp.name) / "enabled"
        if on:
            result[0].FLAG.touch()
        else:
            result[0].FLAG.unlink(missing_ok=True)
        return result

    def test_leader_empty_all_followers_skip_even_when_local_preparation_arrives(self):
        (_, leader, recv, _, _, shared) = self.make()
        requests = [{"request": "preserved"}]
        self.assertEqual(recv.recv_requests(requests), requests)
        leader._launch_ready_store_copies()
        self.assertEqual(leader.calls, 0)
        for rank in range(1, 4):
            (_, value, recv, _, _, _) = self.make(rank, shared)
            value._pending_store_copies["late-local"] = object()
            self.assertEqual(recv.recv_requests(None), requests)
            value._launch_ready_store_copies()
            self.assertEqual(value.calls, 0)

    def test_staggered_file_toggles_keep_one_leader_selected_protocol(self):
        (_, leader, recv, _, _, shared) = self.make()
        recv.recv_requests([])
        leader._launch_ready_store_copies()
        (_, follower, other, _, _, _) = self.make(1, shared, on=False)
        other.recv_requests(None)
        follower._launch_ready_store_copies()
        self.assertEqual(leader.calls, 0)
        self.assertEqual(follower.calls, 0)
        recv.recv_requests([])
        leader._launch_ready_store_copies()
        self.make(1, shared, on=True)[0].FLAG.touch()
        other.recv_requests(None)
        follower._launch_ready_store_copies()
        self.assertEqual(leader.calls, 1)
        self.assertEqual(follower.calls, 1)

    def test_leader_pending_all_ranks_poll(self):
        (_, leader, recv, _, _, shared) = self.make()
        leader._pending_store_copies["new"] = object()
        recv.recv_requests([])
        leader._launch_ready_store_copies()
        self.assertEqual(leader.calls, 1)
        for rank in range(1, 4):
            (_, value, recv, _, _, _) = self.make(rank, shared)
            recv.recv_requests(None)
            value._launch_ready_store_copies()
            self.assertEqual(value.calls, 1)

    def test_new_preparation_is_polled_on_the_next_iteration(self):
        (_, value, recv, _, _, _) = self.make()
        recv.recv_requests([])
        value._pending_store_copies["new"] = object()
        value._launch_ready_store_copies()
        self.assertEqual(value.calls, 0)
        recv.recv_requests([])
        value._launch_ready_store_copies()
        self.assertEqual(value.calls, 1)

    def test_fence_never_skips_after_empty_announcement(self):
        (_, value, recv, _, _, _) = self.make()
        recv.recv_requests([])
        value._fence_store_preparations()
        self.assertEqual(value.calls, 1)
        self.assertFalse(value._l2_force_store_fence)

    def test_receiver_skipped_pass_invalidates_previous_announcement(self):
        (_, value, recv, _, _, _) = self.make()
        recv.recv_requests([])
        recv.recv_requests([], skip=True)
        value._launch_ready_store_copies()
        self.assertEqual(value.calls, 1)

    def test_disabled_preserves_wire_and_polls(self):
        (_, value, recv, _, _, shared) = self.make(on=False)
        self.assertEqual(recv.recv_requests(["x"]), ["x"])
        self.assertFalse(shared["payload"][2])
        value._launch_ready_store_copies()
        self.assertEqual(value.calls, 1)

    def test_unsupported_topologies_fall_back(self):
        for key, new in [("enable_dp_attention", True), ("pp_size", 2), ("tp_size", 8)]:
            with self.subTest(key=key):
                (_, value, recv, parallel, _, shared) = self.make()
                setattr(parallel, key, new)
                recv.recv_requests(["x"])
                self.assertEqual(shared["payload"], ["x"])
                value._launch_ready_store_copies()
                self.assertEqual(value.calls, 1)

    def test_bad_frame_is_rejected_before_skipping(self):
        (_, value, recv, _, _, _) = self.make(1, {"payload": ("bad", [], False)})
        with self.assertRaisesRegex(RuntimeError, "Invalid distributed"):
            recv.recv_requests(None)
        self.assertIsNone(value._l2_store_pending)

    def test_control_messages_are_preserved(self):
        (_, value, recv, _, _, _) = self.make()
        self.assertEqual(recv._broadcast_reqs_across_ranks(["request"], ["abort"]), ["request", "abort"])

    def test_forced_fence_flag_restored_on_exception(self):
        (_, value, recv, _, _, _) = self.make()
        recv.recv_requests([])

        def fail():
            raise RuntimeError("failed fence")

        value._launch_ready_store_copies = fail
        with self.assertRaisesRegex(RuntimeError, "failed fence"):
            value._fence_store_preparations()
        self.assertFalse(value._l2_force_store_fence)

    def test_unrelated_broadcast_is_unchanged(self):
        (_, _, _, _, module, shared) = self.make()
        self.assertEqual(module.broadcast_pyobj(["other"]), ["other"])
        self.assertEqual(shared["payload"], ["other"])

    def test_empty_graph_ledger_skips_only_between_health_polls(self):
        from collections import deque

        (probe, *_) = self.make()
        engine = NS(_runtime=None, graph_to_task={}, _prefetch_queue=deque())

        class Connector:
            def __init__(self):
                self.kv_manager = NS(server_client_mode=False, kv_task_engine=engine)
                self._launched_load_tids = []
                self.calls = 0

            def drain_launched_loads(self):
                self.calls += 1

        probe.install_connector(NS(FlexKVConnector=Connector))
        value = Connector()
        value.drain_launched_loads()
        value.drain_launched_loads()
        self.assertEqual(value.calls, 1)
        value._l2_last_idle_graph_poll -= 2
        value.drain_launched_loads()
        self.assertEqual(value.calls, 2)
        engine.graph_to_task[1] = 1
        value.drain_launched_loads()
        self.assertEqual(value.calls, 3)

    def test_active_queued_remote_runtime_and_unknown_graphs_never_skip(self):
        from collections import deque

        (probe, *_) = self.make()
        for changes in [
            dict(graph_to_task={1: 2}),
            dict(_prefetch_queue=deque([1])),
            dict(_runtime=object()),
            dict(_prefetch=object()),
            dict(graph_to_task=None),
        ]:
            with self.subTest(changes=list(changes)):
                engine = NS(_runtime=None, graph_to_task={}, _prefetch_queue=deque())
                vars(engine).update(changes)
                value = NS(kv_manager=NS(server_client_mode=False, kv_task_engine=engine))
                self.assertFalse(probe.no_background_graphs(value))
        self.assertFalse(probe.no_background_graphs(NS(kv_manager=NS(server_client_mode=True))))
        self.assertFalse(probe.no_background_graphs(NS(kv_manager=NS())))


if __name__ == "__main__":
    unittest.main()
