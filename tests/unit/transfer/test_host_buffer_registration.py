"""host_buffer chunked cudaHostRegister bookkeeping and rollback (#323)."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flexkv.transfer import host_buffer

BASE, KB = 0x100000, 1024


@pytest.fixture
def registered(monkeypatch):
    driver = SimpleNamespace(cudaHostRegister=Mock(return_value=0),
                             cudaHostUnregister=Mock(return_value=0))
    api = (Mock(), Mock())
    monkeypatch.setattr(host_buffer, "_get_cudart", lambda: driver)
    monkeypatch.setattr(host_buffer, "_host_region_api", lambda: api)
    monkeypatch.setattr(host_buffer, "_registered_ranges", {})
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(64 / 1024**2))
    tensor = SimpleNamespace(data_ptr=lambda: BASE, numel=lambda: 128 * KB, element_size=lambda: 1)
    return driver, api, tensor


@pytest.mark.parametrize("chunk_gb,chunks", [(None, 3), ("0", 1)])
def test_registration_is_recorded_and_undone_chunk_by_chunk(registered, monkeypatch,
                                                            chunk_gb, chunks):
    driver, api, tensor = registered
    if chunk_gb:
        monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", chunk_gb)
    host_buffer.cudaHostRegister(tensor)
    assert driver.cudaHostRegister.call_count == chunks
    api[0].assert_called_once_with(BASE, 128 * KB, 60 * KB if chunks > 1 else 0)
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", "0")  # recorded chunks win
    host_buffer.cudaHostUnregister(tensor)
    assert [c.args[0].value for c in driver.cudaHostUnregister.call_args_list] == [
        BASE + i * 60 * KB for i in range(chunks)]
    api[1].assert_called_once_with(BASE)
    assert not host_buffer._registered_ranges


@pytest.mark.parametrize("fail", ["cuda", "metadata"])
def test_failed_registration_rolls_back_and_publishes_nothing(registered, fail):
    driver, api, tensor = registered
    if fail == "cuda":
        driver.cudaHostRegister.side_effect = [0, 1]
        with pytest.raises(RuntimeError, match="offset=61440"):
            host_buffer.cudaHostRegister(tensor)
        api[0].assert_not_called()
    else:
        api[0].side_effect = ValueError("overlap")
        with pytest.raises(ValueError, match="overlap"):
            host_buffer.cudaHostRegister(tensor)
    assert driver.cudaHostUnregister.call_count == driver.cudaHostRegister.call_count - (
        fail == "cuda")
    assert not host_buffer._registered_ranges


def test_unregister_failure_retains_registered_range(registered):
    driver, api, tensor = registered
    host_buffer.cudaHostRegister(tensor)
    driver.cudaHostUnregister.side_effect = [0, 1, 0]
    host_buffer.cudaHostUnregister(tensor)
    api[1].assert_not_called()
    assert BASE in host_buffer._registered_ranges


def test_old_extension_rejects_chunked_ce_before_registration(registered, monkeypatch):
    driver, _, tensor = registered
    monkeypatch.setattr(host_buffer, "_host_region_api", lambda: None)
    monkeypatch.setenv("FLEXKV_USE_CE_TRANSFER_H2D", "1")
    with pytest.raises(RuntimeError, match="Rebuild"):
        host_buffer.cudaHostRegister(tensor)
    driver.cudaHostRegister.assert_not_called()
