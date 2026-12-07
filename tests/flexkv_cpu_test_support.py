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
    """Deterministic chained 128-bit hashes matching the native csrc/hash.cpp contract."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._state = hashlib.blake2b(digest_size=16)
        self._chain_state = None
        self._has_stream_data = False

    def update(self, tensor):
        raw = tensor.numpy().tobytes()
        if not raw:
            return
        if self._chain_state is not None and not self._has_stream_data:
            self._state = hashlib.blake2b(self._chain_state, digest_size=16)
            self._chain_state = None
        self._state.update(raw)
        self._has_stream_data = True

    def _get_chain_bytes(self):
        if self._chain_state is not None and not self._has_stream_data:
            return self._chain_state
        if self._has_stream_data:
            return self._state.digest()
        return None

    def _set_chain_bytes(self, raw):
        self._chain_state = raw
        self._has_stream_data = False
        self._state = hashlib.blake2b(digest_size=16)

    def digest(self):
        raw = (
            self._chain_state
            if self._chain_state is not None and not self._has_stream_data
            else self._state.digest()
        )
        return int.from_bytes(raw, "little")


def _chained_blocks(tokens_np, stride, prior_bytes, out):
    prior = prior_bytes
    for i in range(out.shape[0]):
        blk = tokens_np[i * stride : (i + 1) * stride]
        h = hashlib.blake2b(digest_size=16)
        if prior is not None:
            h.update(prior)
        h.update(blk.tobytes())
        prior = h.digest()
        out[i, 0] = int.from_bytes(prior[:8], "little", signed=True)
        out[i, 1] = int.from_bytes(prior[8:], "little", signed=True)
    return prior


def gen_hashes(hasher, tokens, stride, output):
    out = output.numpy()
    if out.shape[0] == 0:
        return
    prior = _chained_blocks(tokens.numpy(), stride, hasher._get_chain_bytes(), out)
    if prior is not None:
        hasher._set_chain_bytes(prior)


def gen_hashes_chained(tokens, stride, prior_hash, output):
    out = output.numpy()
    if out.shape[0] == 0:
        return
    prior = (
        prior_hash.numpy().tobytes()
        if prior_hash is not None and prior_hash.numel() >= 2
        else None
    )
    _chained_blocks(tokens.numpy(), stride, prior, out)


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
    shim.gen_hashes_chained = gen_hashes_chained
    shim.get_hash_size = lambda: 16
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
