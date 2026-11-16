"""Immutable startup presets; no files or per-request selector polling."""

import os

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class Switch:
    def __init__(self, name, default=False):
        self.name = name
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


def configure(profile):
    if profile not in {"glm52", "dsv41"}:
        raise ValueError("FLEXKV_L2_PROFILE must be glm52 or dsv41")
    if profile == "glm52":
        # The Flash task owner and batch-control candidates were not retained
        # on this model. Its accepted tail-admission change belongs to SGLang.
        os.environ.setdefault("FLEXKV_WHOLE_RESTORE_TAIL", "1")
        return {
            "profile": profile,
            "runtime_hooks": False,
            "whole_restore_tail": os.environ["FLEXKV_WHOLE_RESTORE_TAIL"],
        }
    for name, value in FLASH_DEFAULTS.items():
        os.environ.setdefault(name, value)
        Switch(name)  # Reject malformed values before registering any hook.
    return {"profile": profile, "runtime_hooks": True, "features": {name: os.environ[name] for name in FLASH_DEFAULTS}}
