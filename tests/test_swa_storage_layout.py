"""Tests for SWA StorageEngine backing layout geometry."""

import pytest
import torch

from flexkv.common.config import (GLOBAL_CONFIG_FROM_ENV, CacheConfig, LayerGroupSpec,
                                  ModelConfig, SWAPoolConfig)
from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.storage.storage_engine import StorageEngine, _resolve_pool, build_ssd_handles

pytestmark = pytest.mark.unit


def _model_config():
    return ModelConfig(
        num_layers=2,
        num_kv_heads=1,
        head_size=8,
        kv_dim=1,
        dtype=torch.uint8,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        cp_size=1,
    )


def _capture_allocations(monkeypatch):
    allocations = []

    def fake_allocate(self, device_type, layout, dtype, device_id=0, raw_data=None, **kwargs):
        allocations.append({
            "device_type": device_type,
            "layout": layout,
            "dtype": dtype,
            # Resolved through the same helper the real allocate() uses, so
            # this probe keeps working whichever selector the caller spells.
            "pool_id": _resolve_pool(kwargs.get("pool_id"),
                                     bool(kwargs.get("is_swa", False))),
        })
        return True

    monkeypatch.setattr(StorageEngine, "allocate", fake_allocate)
    return allocations


def _swa_layout_by_device(allocations):
    return {
        item["device_type"]: item["layout"]
        for item in allocations
        if item["pool_id"] is PoolId.SWA
    }


def test_shared_ssd_plan_handles_multiple_devices_and_swa_pages_without_io(monkeypatch, tmp_path):
    for attr in ("cpu_layout_type", "ssd_layout_type"):
        monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, attr, KVCacheLayoutType.BLOCKFIRST)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "max_file_size_gb", -1)
    model = _model_config()
    model.layer_groups = [LayerGroupSpec(1, 1, 8, [0]), LayerGroupSpec(1, 1, 4, [1])]
    dirs = [str(tmp_path / "ssd0"), str(tmp_path / "ssd1")]
    config = CacheConfig(
        enable_ssd=True, num_ssd_blocks=12, ssd_cache_dir=dirs,
        swa=SWAPoolConfig(enabled=True, num_ssd_slots=4, pages_per_slot=2,
                          num_swa_layers=1, bytes_per_token_per_layer=8),
    )
    handles = build_ssd_handles(model, config, 2)
    full, swa = handles[PoolId.FULL_KV], handles[PoolId.SWA]
    assert full.num_blocks_per_file == 6
    assert swa.num_blocks_per_file == 4
    assert full.get_file_list()[0] == [f"{dirs[0]}/flexkv_rsm_ssd_0_0.bin"]
    assert swa.get_file_list()[1] == [f"{dirs[1]}/flexkv_rsm_ssd_swa_1_0.bin"]
    assert full.kv_layout.layer_groups[0].dtype == model.dtype
    assert model.layer_groups[0].dtype is None
    assert not list(tmp_path.iterdir())


def test_swa_storage_layout_uses_tier_specific_slot_counts(monkeypatch, tmp_path):
    allocations = _capture_allocations(monkeypatch)
    cache_config = CacheConfig(
        tokens_per_block=16,
        enable_cpu=True,
        enable_ssd=True,
        enable_3rd_remote=True,
        num_cpu_blocks=64,
        num_ssd_blocks=64,
        num_remote_blocks=64,
        ssd_cache_dir=str(tmp_path / "ssd"),
        remote_cache_path=str(tmp_path / "remote"),
        remote_config_custom={"test": True},
        swa=SWAPoolConfig(
            enabled=True,
            num_slots=3,
            num_ssd_slots=5,
            num_remote_slots=7,
            num_swa_layers=2,
            bytes_per_token_per_layer=8,
            pin_memory=False,
        ),
    )

    StorageEngine(_model_config(), cache_config, num_layers_per_pp_stage=2)

    layouts = _swa_layout_by_device(allocations)
    assert layouts[DeviceType.CPU].num_block == 3
    assert layouts[DeviceType.SSD].num_block == 5
    assert layouts[DeviceType.REMOTE].num_block == 7
    assert layouts[DeviceType.SSD].tokens_per_block == cache_config.tokens_per_block
    assert layouts[DeviceType.REMOTE].tokens_per_block == cache_config.tokens_per_block


def test_swa_storage_layout_skips_empty_optional_tiers(monkeypatch, tmp_path):
    allocations = _capture_allocations(monkeypatch)
    cache_config = CacheConfig(
        tokens_per_block=16,
        enable_cpu=True,
        enable_ssd=True,
        enable_3rd_remote=True,
        num_cpu_blocks=64,
        num_ssd_blocks=64,
        num_remote_blocks=64,
        ssd_cache_dir=str(tmp_path / "ssd"),
        remote_cache_path=str(tmp_path / "remote"),
        remote_config_custom={"test": True},
        swa=SWAPoolConfig(
            enabled=True,
            num_slots=3,
            num_ssd_slots=0,
            num_remote_slots=0,
            num_swa_layers=2,
            bytes_per_token_per_layer=8,
            pin_memory=False,
        ),
    )

    StorageEngine(_model_config(), cache_config, num_layers_per_pp_stage=2)

    layouts = _swa_layout_by_device(allocations)
    assert DeviceType.CPU in layouts
    assert DeviceType.SSD not in layouts
    assert DeviceType.REMOTE not in layouts
