"""Immutable startup presets; no files or per-request selector polling."""

import os

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class Switch:
    def __init__(self, name, default=None):
        self.name = name
        if default is None:
            default = (
                os.getenv("FLEXKV_L2_PROFILE") == "dsv41"
                and FLASH_DEFAULTS.get(name) == "1"
            )
        value = os.environ.get(name, "1" if default else "0").strip().lower()
        if value not in _TRUE | _FALSE:
            raise ValueError(f"{name} must be a boolean, got {value!r}")
        self.enabled = value in _TRUE

    def exists(self):
        """Retain the helper predicate without filesystem I/O or live toggles."""
        return self.enabled


FLASH_DEFAULTS = {
    "FLEXKV_L2_IDLE_STORE": "1",
    "FLEXKV_L2_CPU_SLOT": "1",
    "FLEXKV_L2_STEADY_CPU_SLOT": "1",
    "FLEXKV_L2_ASYNC_STORE": "1",
    "FLEXKV_MOONCAKE_ASYNC_STORE_LOOKUP": "0",
    "FLEXKV_L2_ASYNC_RUNTIME": "1",
    "FLEXKV_L2_ASYNC_HANDOFF": "1",
    "FLEXKV_L2_COMPACT_POLL": "1",
    "FLEXKV_L2_STORE_PRIORITY": "1",
    "FLEXKV_L2_ASYNC_BATCH_ENQUEUE": "1",
    "FLEXKV_L2_PENDING_AFTER_ADMIT": "1",
    "FLEXKV_L2_COMPACT_LOOKUP": "1",
    "FLEXKV_L2_CALLER_PRIORITY": "0",
    "FLEXKV_L2_GIL_SLICE": "0",
    "FLEXKV_BATCH_MAPPING_SNAPSHOT": "1",
    "FLEXKV_ALIGNED_RESTORE_ALLOC": "1",
}


def uses_mooncake_prefetch(cache_config):
    return (
        getattr(cache_config, "use_mooncake_store_backend", False)
        and getattr(cache_config, "enable_chunked_prefetch", False)
    )


def configuration(cache_config=None):
    profile = os.environ.get("FLEXKV_L2_PROFILE", "")
    if profile not in {"", "glm52", "dsv41"}:
        raise ValueError("FLEXKV_L2_PROFILE must be glm52 or dsv41")
    values = {name: Switch(name).exists() for name in FLASH_DEFAULTS}
    async_mooncake = values["FLEXKV_MOONCAKE_ASYNC_STORE_LOOKUP"]
    # Mooncake uses TaskRuntime. The Flash async runtime is CPU-only.
    if async_mooncake or uses_mooncake_prefetch(cache_config):
        values["FLEXKV_L2_ASYNC_RUNTIME"] = False
    values["FLEXKV_L2_ASYNC_STORE"] &= values["FLEXKV_L2_ASYNC_RUNTIME"]
    values["FLEXKV_L2_ASYNC_STORE"] |= async_mooncake
    values["FLEXKV_L2_ASYNC_BATCH_ENQUEUE"] &= values["FLEXKV_L2_ASYNC_STORE"]
    return values
