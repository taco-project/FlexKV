"""Light startup hook for spawned SGLang workers; importing this needs no torch."""

import importlib.abc
import importlib.machinery
import os
import sys


class _PackageLoader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module):
        self.original.exec_module(module)
        # The SDK finishes its normal libtorch setup before its runtime helper
        # modules are imported. This also runs in multiprocessing spawn workers.
        from flexkv.integration.sglang.l2_runtime.bootstrap import install

        install("dsv41")


class _PackageFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "flexkv":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _PackageLoader(spec.loader)
        return spec


def install_if_enabled():
    profile = os.environ.get("FLEXKV_L2_PROFILE")
    if profile == "glm52":
        os.environ.setdefault("FLEXKV_WHOLE_RESTORE_TAIL", "1")
        return
    if profile != "dsv41":
        return
    if "flexkv" in sys.modules:
        from flexkv.integration.sglang.l2_runtime.bootstrap import install

        install("dsv41")
    elif not any(isinstance(value, _PackageFinder) for value in sys.meta_path):
        sys.meta_path.insert(0, _PackageFinder())
