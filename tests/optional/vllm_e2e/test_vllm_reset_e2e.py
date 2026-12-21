"""vLLM + FlexKVConnectorV1: verl's clear (reset_prefix_cache(reset_connector=True)) drops
FlexKV's cache, which then refills. Enable: FLEXKV_TEST_MODEL=<model dir>, vLLM >= 0.13."""
import os
import time

import pytest

from _support.env import requires_cuda

pytest.importorskip("vllm", reason="vLLM not installed")
if not os.environ.get("FLEXKV_TEST_MODEL"):
    pytest.skip("set FLEXKV_TEST_MODEL to a local model dir to run the vLLM e2e",
                allow_module_level=True)

PROMPTS = [f"[{i}] {p * 800}" for i, p in enumerate(["你有什么爱好？", "你有什么梦想？"])]


def _retry(fn):  # FlexKV's async put holds GPU blocks: reset returns False until it lands
    for _ in range(50):
        if fn() is not False:
            return True
        time.sleep(0.1)
    return False


@requires_cuda()
def test_verl_clear_drops_flexkv_and_it_refills(monkeypatch):
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    if not os.environ.get("FLEXKV_CONFIG_PATH"):
        monkeypatch.setenv("FLEXKV_CPU_CACHE_GB", os.environ.get("FLEXKV_CPU_CACHE_GB", "8"))
    llm = LLM(model=os.environ["FLEXKV_TEST_MODEL"], max_model_len=8192,
              gpu_memory_utilization=0.5, enable_prefix_caching=True, disable_log_stats=False,
              kv_transfer_config=KVTransferConfig(kv_connector="FlexKVConnectorV1",
                                                  kv_role="kv_both"))

    def external_hits():
        """(hits, queries) FlexKV served to one generate() of PROMPTS."""
        def counters():
            values = {m.name: getattr(m, "value", 0) for m in llm.get_metrics()}
            return [values.get(f"vllm:external_prefix_cache_{k}", 0) for k in ("hits", "queries")]
        before = counters()
        llm.generate(PROMPTS, SamplingParams(max_tokens=8, temperature=0))
        return tuple(a - b for a, b in zip(counters(), before))

    external_hits()                                   # warm FlexKV (+ local GPU)
    assert _retry(lambda: llm.reset_prefix_cache(reset_connector=True))   # verl's clear
    hits1, queries1 = external_hits()
    assert hits1 < 0.1 * max(queries1, 1), f"stale FlexKV hits after clear ({hits1}/{queries1})"
    assert _retry(llm.reset_prefix_cache)             # local only: FlexKV must serve
    assert external_hits()[0] > hits1, "FlexKV not engaged, or did not refill after the clear"
