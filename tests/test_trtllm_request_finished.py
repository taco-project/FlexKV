"""FlexKV's TensorRT-LLM connector without TensorRT-LLM: when TensorRT-LLM may
free the blocks of a request that ends while FlexKV still loads into them."""
import importlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from flexkv.common.request import KVResponse, KVResponseStatus

pytestmark = pytest.mark.unit

TOKENS_PER_BLOCK = 32


class KvCacheConnectorScheduler:
    """The TensorRT-LLM base classes, as far as the adapter uses them."""

    def __init__(self, config=None):
        self._config = config


class KvCacheConnectorWorker:
    def __init__(self, config=None):
        self._config = config
        self._metadata = None

    def bind_connector_meta(self, metadata):
        self._metadata = metadata


@pytest.fixture
def adapter(monkeypatch):
    """trtllm_adapter, imported with the TensorRT-LLM names it uses replaced."""
    kv_connector = types.ModuleType("tensorrt_llm._torch.pyexecutor.kv_cache_connector")
    kv_connector.KvCacheConnectorScheduler = KvCacheConnectorScheduler
    kv_connector.KvCacheConnectorWorker = KvCacheConnectorWorker
    kv_connector.SchedulerOutput = SimpleNamespace
    batch_manager = types.ModuleType("tensorrt_llm.bindings.internal.batch_manager")
    batch_manager.LlmRequest = object
    executor = types.ModuleType("tensorrt_llm.bindings.executor")
    executor.ExecutorConfig = object
    for name in ("tensorrt_llm", "tensorrt_llm.bindings", "tensorrt_llm.bindings.internal",
                 "tensorrt_llm._torch", "tensorrt_llm._torch.pyexecutor"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for module in (kv_connector, batch_manager, executor):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    # Llama-3.1-8B, as AutoConfig reads its config.json
    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda path, **kwargs: SimpleNamespace(
        num_hidden_layers=32, hidden_size=4096, num_attention_heads=32, num_key_value_heads=8,
        head_dim=128))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.delenv("FLEXKV_CONFIG_PATH", raising=False)
    monkeypatch.setenv("FLEXKV_CPU_CACHE_GB", "1")
    for name in ("flexkv.integration.tensorrt_llm.utils", "flexkv.integration.tensorrt_llm.meta",
                 "flexkv.integration.tensorrt_llm.trtllm_adapter"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("flexkv.integration.tensorrt_llm.trtllm_adapter")
    monkeypatch.setattr(module, "KVManager", _FakeKVManager)
    return module


class _FakeKVManager:
    """KVManager with the first block of every prompt cached; try_wait returns
    the responses of the tasks a test has finished."""

    def __init__(self, *args, **kwargs):
        self.responses = {}
        self.next_task_id = 0
        self.put_matches = 0

    def start(self):
        pass

    def get_match(self, token_ids, token_mask=None, namespace=None):
        self.next_task_id += 1
        mask = np.zeros(len(token_ids), dtype=bool)
        mask[:TOKENS_PER_BLOCK] = True
        return self.next_task_id, mask

    def put_match(self, token_ids, namespace=None):
        self.next_task_id += 1
        self.put_matches += 1
        return self.next_task_id, np.ones(len(token_ids), dtype=bool)

    def launch(self, task_ids, slot_mappings):
        pass

    def cancel(self, task_ids):
        pass

    def try_wait(self, task_ids):
        return {task_id: self.responses.pop(task_id) for task_id in task_ids if task_id in self.responses}

    def finish(self, task_id, status=KVResponseStatus.SUCCESS):
        self.responses[task_id] = KVResponse(status=status, task_id=task_id, return_mask=None)


class _Request:
    """The LlmRequest fields RequestWrapper reads."""

    def __init__(self, request_id, num_tokens=100):
        self.request_id = request_id
        self.prompt_len = num_tokens
        self.num_connector_matched_tokens = 0
        self.is_finished = False
        self.is_finished_normal = False
        self._tokens = list(range(num_tokens))

    def get_tokens(self):
        return [self._tokens]


def _trt_config():
    mapping = SimpleNamespace(tp_rank=0, node_rank=0, tp_size=1, enable_attention_dp=False, dp_size=1,
                              pp_size=1, pp_rank=0, cp_size=1, cp_rank=0, nnodes=1, local_rank=0)
    return SimpleNamespace(mapping=mapping, tokens_per_block=TOKENS_PER_BLOCK,
                           hf_model_dir="Llama-3.1-8B", pytorch_backend_config=None)


def _connectors(adapter):
    scheduler = adapter.FlexKVSchedulerConnector(_trt_config())
    worker = adapter.FlexKVWorkerConnector.__new__(adapter.FlexKVWorkerConnector)
    KvCacheConnectorWorker.__init__(worker)
    return scheduler, worker


def _step(scheduler, worker):
    """The connector part of one TensorRT-LLM step: the scheduler's metadata reaches
    the worker, whose get_finished returns (finished saving, finished loading)."""
    worker.bind_connector_meta(scheduler.build_connector_meta(SimpleNamespace()))
    return worker.get_finished([], [])


def _start_load(scheduler, worker, request):
    num_tokens, load_async = scheduler.get_num_new_matched_tokens(request, 0)
    assert (num_tokens, load_async) == (TOKENS_PER_BLOCK, True)
    request.num_connector_matched_tokens = num_tokens  # set by TensorRT-LLM after the match
    scheduler.update_state_after_alloc(request, block_ids=[3, 4, 5, 6])
    assert _step(scheduler, worker) == ([], [])  # launches the GET
    (task_id,) = scheduler.get_tasks
    return task_id


def test_request_ended_while_loading_is_released_when_the_get_is_done(adapter):
    """A request cancelled while its GET runs keeps its blocks until the GET is done,
    and is then reported in finished_sending, the only report on which TensorRT-LLM
    frees the blocks of a request whose request_finished returned True."""
    scheduler, worker = _connectors(adapter)
    request = _Request(request_id=11)
    get_id = _start_load(scheduler, worker, request)

    request.is_finished = True  # cancelled: finished, not normally
    assert scheduler.request_finished(request, [3, 4, 5, 6]) is True
    assert scheduler.flexkv_manager.put_matches == 0
    assert _step(scheduler, worker) == ([], [])  # the GET still runs

    scheduler.flexkv_manager.finish(get_id)
    finished_saving, _ = _step(scheduler, worker)
    assert finished_saving == [11]
    assert _step(scheduler, worker) == ([], [])  # reported once


def test_request_finished_after_its_load_is_put_and_reported_once(adapter):
    scheduler, worker = _connectors(adapter)
    request = _Request(request_id=12)
    get_id = _start_load(scheduler, worker, request)
    scheduler.flexkv_manager.finish(get_id)
    assert _step(scheduler, worker) == ([], [12])

    request._tokens += [7, 8, 9]
    request.is_finished = request.is_finished_normal = True
    assert scheduler.request_finished(request, [3, 4, 5, 6]) is True  # the PUT reads the blocks
    assert _step(scheduler, worker) == ([], [])  # launches the PUT
    (put_id,) = scheduler.put_tasks
    scheduler.flexkv_manager.finish(put_id)
    assert _step(scheduler, worker) == ([12], [])
    assert _step(scheduler, worker) == ([], [])


@pytest.mark.parametrize("status", [KVResponseStatus.FAILED, KVResponseStatus.CANCELLED])
def test_request_ended_while_its_get_fails_is_freed_and_not_reported_failed(adapter, status):
    """A failed GET is reported in failed_recving, and the workers then raise. A request
    that already ended has nothing left to load, so it is only freed."""
    scheduler, worker = _connectors(adapter)
    request = _Request(request_id=13)
    get_id = _start_load(scheduler, worker, request)

    request.is_finished = True  # cancelled: finished, not normally
    assert scheduler.request_finished(request, [3, 4, 5, 6]) is True

    scheduler.flexkv_manager.finish(get_id, status)
    assert _step(scheduler, worker) == ([13], [])
    assert _step(scheduler, worker) == ([], [])  # reported once
