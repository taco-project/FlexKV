"""Opt-in pytest plugin for cross-platform CPU control-plane tests without native FlexKV.

Works on both Linux CI containers and macOS dev machines whenever the native
``flexkv.c_ext`` extension is not installed. Keeps ``importlib.util.find_spec("flexkv.c_ext")``
untouched so native/GPU tests stay accurately gated.
"""

import ctypes
import hashlib
from importlib import import_module
from importlib.util import find_spec
import sys
from types import ModuleType
from unittest.mock import patch


class Hasher:
    """Deterministic cumulative hashes with the native tensor interface."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._state = hashlib.blake2b(digest_size=8)

    def update(self, tensor):
        self._state.update(tensor.numpy().tobytes())

    def digest(self):
        return int.from_bytes(self._state.digest(), "little")


def gen_hashes(hasher, tokens, stride, output):
    for i in range(output.numel()):
        hasher.update(tokens[i * stride:(i + 1) * stride])
        output.numpy()[i] = hasher.digest()


class NativeOnly:
    def __init__(self, *args, **kwargs):
        raise AssertionError("Test tried to use the native data plane")


def _make_cdll_interposer(real_cdll):
    def load_library(name, *args, **kwargs):
        if isinstance(name, str):
            if name == "libc.so.6" and sys.platform == "darwin":
                return real_cdll(None, *args, **kwargs)
            if name.startswith(("libcudart.so", "libamdhip64.so")):
                try:
                    return real_cdll(name, *args, **kwargs)
                except OSError:
                    return object()
        return real_cdll(name, *args, **kwargs)

    return load_library


def load_control_plane():
    if ("flexkv.integration.sglang.connector" in sys.modules
            or find_spec("flexkv.c_ext") is not None):
        return

    # Exercise comm's actual libc fallback before interposing GPU runtime libs.
    # None of these tests may run GPU IPC/DMA.
    import_module("flexkv.integration.sglang.comm")
    load_library = _make_cdll_interposer(ctypes.CDLL)

    shim = ModuleType("flexkv.c_ext")
    shim.Hasher = Hasher
    shim.gen_hashes = gen_hashes
    shim.get_hash_size = lambda: 8
    # Metadata-only capability flag checked by pure-Python layer-split planning.
    shim.supports_layer_sharded_kv = True
    for name in (
        "CRadixNode", "CRadixTreeIndex", "CMatchResult",
        "transfer_kv_blocks", "transfer_kv_blocks_ssd",
        "TPTransferThreadGroup", "LayerwiseTransferGroup",
    ):
        setattr(shim, name, NativeOnly)
    # Leave existing native-only test gates intact after loading the Python
    # control plane. Those tests must still discover the actual extension.
    sys.modules["flexkv.c_ext"] = shim
    try:
        with patch.object(ctypes, "CDLL", load_library):
            import_module("flexkv.integration.sglang.connector")
            import_module("flexkv.prefetch.planner")
            import_module("flexkv.kvtask")
        # Some CPU tests inspect the package attribute to skip native variants.
        # Keep importlib.import_module("flexkv.c_ext") gated on a real build.
        import_module("flexkv").c_ext = shim
    finally:
        sys.modules.pop("flexkv.c_ext", None)


def pytest_configure():
    load_control_plane()
