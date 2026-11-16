"""Pack the shared Python runtime with an explicitly supplied validated ELF.

This preserves the measured native binary instead of silently recompiling it.
The output is a CPython 3.12 Linux x86_64 ROCm 7.2 deployment artifact.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(repo, native, output, version=None):
    core = native.read_bytes()
    if core[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", core, 18)[0] != 62:
        raise ValueError(
            "The native artifact must be a little-endian ELF64 x86_64 shared library"
        )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    version = version or f"0.0.0+rocm72.native.l2.20261116.g{commit[:12]}"
    if any(value in version for value in ["/", "\\", "\n", " "]):
        raise ValueError("Invalid wheel version")
    dist = f"flexkv-{version}.dist-info"
    entries = {}
    for path in sorted((repo / "flexkv").rglob("*.py")):
        if "__pycache__" not in path.parts:
            entries[str(path.relative_to(repo))] = path.read_bytes()
    entries["flexkv/c_ext.so"] = core
    build_info = {
        "source_commit": commit,
        "version": version,
        "profiles": ["glm52", "dsv41"],
        "python": "3.12",
        "platform": "linux_x86_64",
        "torch": "2.11.0+rocm7.2",
        "rocm": "7.2",
        "native_sha256": digest(core),
        "native_recompiled": False,
        "startup_interposition": False,
        "serving_optimizations": "Direct SGLang/FlexKV source methods; no .pth or import hooks",
        "native_provenance": "Preserved Flash full-model L2 runtime c_ext.so; source and validation in delivery lock",
        "python_files": {
            name: digest(data) for name, data in entries.items() if name.endswith(".py")
        },
    }
    entries["flexkv/_l2_wheel_build.json"] = json.dumps(build_info, indent=2).encode()
    requirements = [
        value.strip()
        for value in (repo / "requirements.txt").read_text().splitlines()
        if value.strip() and not value.lstrip().startswith("#")
    ]
    requirements = [
        "torch==2.11.0" if value.startswith("torch") else value
        for value in requirements
    ]
    metadata = [
        "Metadata-Version: 2.4",
        "Name: flexkv",
        f"Version: {version}",
        "Summary: Shared FlexKV L2 runtime for GLM52 and DeepSeek V4.1 Flash on ROCm",
        "Requires-Python: >=3.12,<3.13",
        "License-Expression: Apache-2.0",
        "License-File: licenses/LICENSE",
    ]
    metadata += ["Requires-Dist: " + value for value in requirements]
    entries[dist + "/METADATA"] = ("\n".join(metadata) + "\n\n").encode()
    entries[dist + "/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: validated-runtime-pack (20261116)\n"
        b"Root-Is-Purelib: false\nTag: cp312-cp312-linux_x86_64\n"
    )
    entries[dist + "/top_level.txt"] = b"flexkv\n"
    entries[dist + "/licenses/LICENSE"] = (repo / "LICENSE").read_bytes()
    records = io.StringIO()
    writer = csv.writer(records, lineterminator="\n")
    for name, data in sorted(entries.items()):
        value = (
            base64.urlsafe_b64encode(hashlib.sha256(data).digest())
            .rstrip(b"=")
            .decode()
        )
        writer.writerow([name, "sha256=" + value, len(data)])
    writer.writerow([dist + "/RECORD", "", ""])
    entries[dist + "/RECORD"] = records.getvalue().encode()
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"flexkv-{version}-cp312-cp312-linux_x86_64.whl"
    with zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as wheel:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 16, 0, 0, 0))
            info.external_attr = 0o644 << 16
            wheel.writestr(
                info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6
            )
    return {
        "path": str(target),
        "sha256": digest(target.read_bytes()),
        "bytes": target.stat().st_size,
        "entries": len(entries),
        **build_info,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version")
    args = parser.parse_args()
    result = build(
        Path(__file__).resolve().parents[1], args.native, args.output, args.version
    )
    print(json.dumps(result, indent=2))
