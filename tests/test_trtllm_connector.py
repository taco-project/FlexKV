"""FlexKV's TensorRT-LLM connector without TensorRT-LLM: the model geometry it
reads from the HF config, the GPU layout it registers for the KV pool, and how
a finished GET reaches TensorRT-LLM."""
import importlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flexkv.common.config import UserConfig
from flexkv.common.request import KVResponse, KVResponseStatus
from flexkv.integration.config import FlexKVConfig

pytestmark = pytest.mark.unit

TOKENS_PER_BLOCK = 32
NUM_BLOCKS = 64

# Fields of the models' config.json that FlexKV reads (head_dim as transformers exposes it).
HF_CONFIGS = {
    # GQA, config has head_dim
    "Llama-3.1-8B": dict(num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
                         num_key_value_heads=8, head_dim=128),
    # GQA, Qwen2Config has no head_dim (3584 / 28 = 128)
    "Qwen2.5-7B-Instruct": dict(num_hidden_layers=28, hidden_size=3584, num_attention_heads=28,
                                num_key_value_heads=4),
    # plain MHA
    "Llama-2-7B": dict(num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
                       num_key_value_heads=32, head_dim=128),
    # GQA, MistralConfig sets head_dim=None
    "Mistral-7B": dict(num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
                       num_key_value_heads=8, head_dim=None),
    # a single KV head (MQA)
    "MQA": dict(num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
                num_key_value_heads=1, head_dim=128),
    # GQA with fewer KV heads than a TP8 deployment has ranks
    "Qwen3-30B-A3B": dict(num_hidden_layers=48, hidden_size=2048, num_attention_heads=32,
                          num_key_value_heads=4, head_dim=128),
}
# model -> (num_kv_heads, head_size)
GEOMETRY = {
    "Llama-3.1-8B": (8, 128),
    "Qwen2.5-7B-Instruct": (4, 128),
    "Llama-2-7B": (32, 128),
    "Mistral-7B": (8, 128),
    "MQA": (1, 128),
    "Qwen3-30B-A3B": (4, 128),
}


def _fake_transformers(monkeypatch, from_pretrained):
    module = types.ModuleType("transformers")
    module.AutoConfig = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", module)


@pytest.fixture
def hf_model(monkeypatch):
    def from_pretrained(path, **kwargs):
        return SimpleNamespace(**HF_CONFIGS[path])

    _fake_transformers(monkeypatch, from_pretrained)


def _trt_config(model, tp_size=1, enable_attention_dp=False):
    mapping = SimpleNamespace(tp_rank=0, node_rank=0, tp_size=tp_size,
                              enable_attention_dp=enable_attention_dp, dp_size=1,
                              pp_size=1, pp_rank=0, cp_size=1, cp_rank=0, nnodes=1, local_rank=0)
    return SimpleNamespace(mapping=mapping, tokens_per_block=TOKENS_PER_BLOCK, hf_model_dir=model,
                           pytorch_backend_config=None)


def _flexkv_config(trt_config):
    config = FlexKVConfig(user_config=UserConfig(cpu_cache_gb=1))
    config.post_init_from_trt_config(trt_config)
    return config


@pytest.mark.parametrize("model", sorted(GEOMETRY))
def test_model_geometry_matches_hf_config(hf_model, model):
    config = _flexkv_config(_trt_config(model))
    model_config = config.model_config
    assert (model_config.num_kv_heads, model_config.head_size) == GEOMETRY[model]
    assert model_config.kv_dim == 2


def test_unreadable_model_config_fails(monkeypatch):
    def from_pretrained(path, **kwargs):
        raise OSError(f"{path} is not a model directory")

    _fake_transformers(monkeypatch, from_pretrained)
    with pytest.raises(RuntimeError, match="is not a model directory"):
        _flexkv_config(_trt_config("missing"))


class KvCacheConnectorScheduler:
    """The TensorRT-LLM base classes, as far as the adapter uses them."""

    def __init__(self, llm_args=None):
        self._llm_args = llm_args


class KvCacheConnectorWorker:
    def __init__(self, llm_args=None):
        self._llm_args = llm_args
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
    for name in ("flexkv.integration.tensorrt_llm.utils", "flexkv.integration.tensorrt_llm.meta",
                 "flexkv.integration.tensorrt_llm.trtllm_adapter"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("flexkv.integration.tensorrt_llm.trtllm_adapter")


class _RecordingTPClient:
    device_id = 0

    def register_to_server(self, gpu_blocks, gpu_layout, override_device_id=None):
        self.gpu_blocks, self.gpu_layout = gpu_blocks, gpu_layout


def _register(adapter, config, pool):
    worker = adapter.FlexKVWorkerConnector.__new__(adapter.FlexKVWorkerConnector)
    worker.flexkv_config = config
    worker.tp_client = _RecordingTPClient()
    worker.register_kv_caches(pool)
    return worker.tp_client.gpu_layout


def _trt_pool(num_layers, kv_factor, heads_per_rank, head_size):
    """TensorRT-LLM's primary pool: [blocks, layers, kv_factor, heads_per_rank * head_size * tokens]."""
    return torch.empty(NUM_BLOCKS, num_layers, kv_factor, heads_per_rank * head_size * TOKENS_PER_BLOCK,
                       dtype=torch.bfloat16, device="meta")


@pytest.mark.parametrize("model,tp_size,enable_attention_dp", [
    ("Llama-3.1-8B", 1, False),
    ("Llama-3.1-8B", 2, False),
    ("Llama-3.1-8B", 8, False),
    ("Llama-3.1-8B", 2, True),
    ("Qwen2.5-7B-Instruct", 2, False),
    ("Llama-2-7B", 1, False),
    ("Llama-2-7B", 4, False),
    ("Mistral-7B", 2, False),
    ("MQA", 4, False),
    ("Qwen3-30B-A3B", 8, True),
])
def test_registered_gpu_layout_matches_trt_pool(monkeypatch, hf_model, adapter, model, tp_size,
                                                enable_attention_dp):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = _flexkv_config(_trt_config(model, tp_size, enable_attention_dp))
    num_kv_heads, head_size = GEOMETRY[model]
    # TensorRT-LLM gives each rank ceil(num_kv_heads / tp_size) heads, all of them under attention DP.
    pool_tp_size = 1 if enable_attention_dp else tp_size
    pool = _trt_pool(HF_CONFIGS[model]["num_hidden_layers"], 2, -(-num_kv_heads // pool_tp_size), head_size)

    layout = _register(adapter, config, pool)

    # A single registered tensor is copied with the layout's chunk size and strides.
    assert layout.get_chunk_size() == pool.shape[3]
    assert layout.get_kv_stride() == pool.stride(2)
    assert layout.get_layer_stride() == pool.stride(1)
    assert layout.get_block_stride() == pool.stride(0)
    assert layout.num_kv_heads == num_kv_heads


def test_registered_gpu_layout_matches_mla_pool(monkeypatch, adapter):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _fake_transformers(monkeypatch, lambda path, **kwargs: SimpleNamespace(
        num_hidden_layers=61, qk_nope_head_dim=128, qk_rope_head_dim=64, kv_lora_rank=512))
    config = _flexkv_config(_trt_config("DeepSeek-V3", tp_size=8))
    pool = _trt_pool(61, 1, 1, 576)

    layout = _register(adapter, config, pool)

    assert (layout.num_head, layout.head_size, layout.kv_dim) == (1, 576, 1)
    assert layout.get_block_stride() == pool.stride(0)


def test_registration_rejects_pool_that_does_not_match_model(monkeypatch, hf_model, adapter):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = _flexkv_config(_trt_config("Llama-3.1-8B", tp_size=2))
    pool = _trt_pool(32, 2, 8, 128)  # all 8 KV heads, but tp_size=2 puts 4 on each rank

    with pytest.raises(ValueError, match="does not match"):
        _register(adapter, config, pool)


def test_registration_rejects_kv_heads_replicated_across_ranks(monkeypatch, hf_model, adapter):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = _flexkv_config(_trt_config("Qwen3-30B-A3B", tp_size=8))
    pool = _trt_pool(48, 2, 1, 128)  # TensorRT-LLM: ceil(4 / 8) = 1 head per rank

    with pytest.raises(ValueError, match="not divisible by tp_size=8"):
        _register(adapter, config, pool)


class _Request:
    """The LlmRequest fields RequestWrapper reads."""

    def __init__(self, request_id, num_tokens=64):
        self.request_id = request_id
        self.prompt_len = num_tokens
        self.num_connector_matched_tokens = 0
        self._tokens = list(range(num_tokens))

    def get_tokens(self):
        return [self._tokens]


class _FakeKVManager:
    """KVManager with a prefix of every request cached; try_wait returns the given responses."""

    def __init__(self, *args, **kwargs):
        self.responses = {}
        self.next_task_id = 0

    def start(self):
        pass

    def get_match(self, token_ids, token_mask=None, namespace=None):
        self.next_task_id += 1
        return self.next_task_id, np.ones(len(token_ids), dtype=bool)

    def launch(self, task_ids, slot_mappings):
        pass

    def cancel(self, task_ids):
        pass

    def try_wait(self, task_ids):
        return {task_id: self.responses.pop(task_id) for task_id in task_ids if task_id in self.responses}


def _worker(adapter):
    worker = adapter.FlexKVWorkerConnector.__new__(adapter.FlexKVWorkerConnector)
    KvCacheConnectorWorker.__init__(worker)
    return worker


def _load_one_request(monkeypatch, adapter, status):
    """Run one async load through the connector, as TensorRT-LLM drives it, with
    the GET ending in ``status``. Returns the worker with the metadata of the step
    in which the GET ended bound."""
    monkeypatch.delenv("FLEXKV_CONFIG_PATH", raising=False)
    monkeypatch.setattr(adapter, "KVManager", _FakeKVManager)
    scheduler = adapter.FlexKVSchedulerConnector(_trt_config("Llama-3.1-8B"))
    worker = _worker(adapter)
    request = _Request(request_id=11)

    num_tokens, load_async = scheduler.get_num_new_matched_tokens(request, 0)
    assert (num_tokens, load_async) == (32, True)
    request.num_connector_matched_tokens = num_tokens  # set by TensorRT-LLM after the match
    scheduler.update_state_after_alloc(request, block_ids=[3, 4])
    worker.bind_connector_meta(scheduler.build_connector_meta(SimpleNamespace()))  # launches the GET
    assert worker.get_finished([], [11]) == ([], [])

    (task_id,) = scheduler.get_tasks
    scheduler.flexkv_manager.responses[task_id] = KVResponse(status=status, task_id=task_id,
                                                             return_mask=None)
    worker.bind_connector_meta(scheduler.build_connector_meta(SimpleNamespace()))
    return worker


def test_successful_get_is_reported_loaded(monkeypatch, hf_model, adapter):
    worker = _load_one_request(monkeypatch, adapter, KVResponseStatus.SUCCESS)
    assert worker.get_finished([], []) == ([], [11])


@pytest.mark.parametrize("status", [KVResponseStatus.FAILED, KVResponseStatus.CANCELLED])
def test_failed_get_is_not_reported_loaded(monkeypatch, hf_model, adapter, status):
    """TensorRT-LLM resumes a loaded request with the matched tokens counted as
    computed, so a GET that did not write the blocks must never be reported loaded."""
    worker = _load_one_request(monkeypatch, adapter, status)
    assert worker._metadata.finished_recving == []
    with pytest.raises(RuntimeError, match=r"failed to load the KV cache of requests \[11\]"):
        worker.get_finished([], [])


def test_failed_get_is_reported_once(monkeypatch, hf_model, adapter):
    monkeypatch.setattr(adapter, "KVManager", _FakeKVManager)
    scheduler = adapter.FlexKVSchedulerConnector(_trt_config("Llama-3.1-8B"))
    scheduler.failed_recving.add(11)

    assert scheduler.build_connector_meta(SimpleNamespace()).failed_recving == [11]
    assert scheduler.build_connector_meta(SimpleNamespace()).failed_recving == []
