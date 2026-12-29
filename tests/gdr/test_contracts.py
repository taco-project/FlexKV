"""CPU fake-CUDA/verbs contracts, not hardware validation.

Run explicitly with: python tests/gdr/test_contracts.py
Only the standard library and a C++17 compiler are required.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _cxx_link_flags(cxx):
    """GCC < 9 keeps std::filesystem in a separate archive."""
    ident = subprocess.run(
        [cxx, "--version"], check=True, capture_output=True, text=True
    ).stdout.lower()
    major = subprocess.run(
        [cxx, "-dumpversion"], check=True, capture_output=True, text=True
    ).stdout.strip().split(".")[0]
    return ["-lstdc++fs"] if "clang" not in ident and major.isdigit() and int(major) < 9 else []


class Contracts(unittest.TestCase):
    def test_native_and_mapped_runtime(self):
        cxx = os.environ.get("CXX", "c++")
        link_flags = _cxx_link_flags(cxx)
        environment = os.environ.copy()
        environment.pop("FLEXKV_GDR_SKIP_FLUSH", None)
        with tempfile.TemporaryDirectory() as temp:
            for backend in ("native", "mapped"):
                with self.subTest(backend=backend):
                    binary = Path(temp) / backend
                    defines = ["-DFLEXKV_ENABLE_GDR"]
                    if backend == "mapped":
                        defines.append("-DFLEXKV_GDR_MAPPED")
                    command = [
                        cxx, "-std=c++17", "-pthread", *defines,
                        "-Itests/gdr/fakes", "-Icsrc", "tests/gdr/native_contract.cpp",
                        "csrc/gdr/runtime.cpp", "csrc/gdr/transport.cpp",
                        "csrc/device_thread_pool.cpp", "-o", str(binary), *link_flags,
                    ]
                    subprocess.run(command, cwd=ROOT, check=True, timeout=120)
                    subprocess.run([str(binary)], check=True, env=environment, timeout=30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
