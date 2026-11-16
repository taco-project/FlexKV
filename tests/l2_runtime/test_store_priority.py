import threading
from types import SimpleNamespace as NS
import pytest
from flexkv.integration.sglang.l2_runtime.handoff_runtime import HandoffRuntime


@pytest.fixture
def owner():
    value = HandoffRuntime(object())
    value.start()
    try:
        yield value
    finally:
        value.stop()


def test_paused_store_queue_does_not_delay_caller_gets(owner):
    entered = threading.Event()
    owner.pause()
    job = owner.submit(entered.set)
    caller = threading.get_ident()
    assert [owner.call(threading.get_ident) for _ in range(32)] == [caller] * 32
    assert not entered.is_set() and (not job.done())
    owner.resume()
    assert entered.wait(2)
    job.result(2)


def test_pause_allows_current_job_to_finish_without_starting_second(owner):
    first = threading.Event()
    release = threading.Event()
    second = threading.Event()
    a = owner.submit(lambda: (first.set(), release.wait(2)))
    try:
        assert first.wait(2)
        b = owner.submit(second.set)
        owner.pause()
        release.set()
        a.result(2)
        assert not second.wait(0.03)
        assert owner.call(lambda: 42) == 42
    finally:
        release.set()
        owner.resume()
    b.result(2)


def test_fence_unpauses_and_drains_accepted_commands(owner):
    owner.pause()
    jobs = [owner.submit(lambda i=i: i) for i in range(32)]
    owner.flush(2)
    assert [job.result(2) for job in jobs] == list(range(32))


def test_shutdown_unpauses_without_abandoning_sources(owner):
    owner.pause()
    values = []
    jobs = [owner.submit(values.append, i) for i in range(32)]
    owner.stop()
    assert values == list(range(32)) and all(j.done() for j in jobs)


def scheduler(owner, tmp_path, monkeypatch, *, batch=True, fail=False, enabled=True):
    from flexkv.integration.sglang.l2_runtime import async_store as async_store

    flag = tmp_path / "priority"
    flag.touch()
    monkeypatch.setenv("FLEXKV_L2_STORE_PRIORITY", "1" if enabled else "0")
    launched = threading.Event()

    class Scheduler:
        tree_cache = NS(flexkv_connector=NS(kv_manager=NS(kv_task_engine=NS(_runtime=owner))))

        def get_next_disagg_prefill_batch_to_run(self):
            assert owner.is_owner is False
            assert owner.call(threading.get_ident) == threading.get_ident()
            if fail:
                raise RuntimeError("admission failure")
            return NS(batch_to_run=object() if batch else None)

        def run_batch(self):
            launched.set()
            return 42

        def on_idle(self):
            return 17

    async_store.install_scheduler_phase(NS(Scheduler=Scheduler))
    return (Scheduler(), flag, launched)


def test_actual_phase_wrapper_resumes_stores_after_model_launch(owner, tmp_path, monkeypatch):
    (value, flag, launched) = scheduler(owner, tmp_path, monkeypatch)
    value.get_next_disagg_prefill_batch_to_run()
    job = owner.submit(lambda: launched.is_set())
    assert owner.paused and (not job.done())
    assert value.run_batch() == 42
    assert job.result(2) is True


def test_no_batch_and_idle_resume_store_progress(owner, tmp_path, monkeypatch):
    (value, flag, launched) = scheduler(owner, tmp_path, monkeypatch, batch=False)
    owner.pause()
    job = owner.submit(lambda: 42)
    value.get_next_disagg_prefill_batch_to_run()
    assert job.result(2) == 42
    owner.pause()
    job = owner.submit(lambda: 43)
    assert value.on_idle() == 17 and job.result(2) == 43


def test_admission_error_resumes_retained_older_jobs(owner, tmp_path, monkeypatch):
    (value, flag, launched) = scheduler(owner, tmp_path, monkeypatch, fail=True)
    owner.pause()
    job = owner.submit(lambda: 42)
    with pytest.raises(RuntimeError, match="admission failure"):
        value.get_next_disagg_prefill_batch_to_run()
    assert job.result(2) == 42


def test_disabled_startup_preset_does_not_leave_jobs_paused(owner, tmp_path, monkeypatch):
    (value, flag, launched) = scheduler(owner, tmp_path, monkeypatch, enabled=False)
    owner.pause()
    value.get_next_disagg_prefill_batch_to_run()
    job = owner.submit(lambda: 42)
    value.on_idle()
    assert job.result(2) == 42
