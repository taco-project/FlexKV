# SPDX-License-Identifier: Apache-2.0
"""Run one CI tier and audit the required DP lifecycle cases independently of discovery."""
import argparse
import json
import os
import subprocess
import sys
from importlib import import_module, metadata
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TESTS = ROOT / "tests"
REQUIRED = Path(__file__).with_name("dp_required.json")
PHASES = {"setup": "passed", "call": "passed", "teardown": "passed"}


def wheel_modules():
    package = Path(metadata.distribution("flexkv").locate_file("flexkv")).resolve()
    modules = {}
    for name in ("flexkv.kvtask", "flexkv.server.server", "flexkv.c_ext"):
        path = Path(import_module(name).__file__).resolve()
        if not path.is_relative_to(package) or not path.name.endswith(tuple(EXTENSION_SUFFIXES)):
            raise RuntimeError(f"Expected {name} from the installed release wheel, got {path}")
        modules[name] = str(path)
    return modules


def approved_ssd():
    # The hardware provider designates the physical SSD partition. Inspect
    # mount metadata only. A writable temporary directory alone is not proof.
    root = Path(os.environ["FLEXKV_DP_SSD_ROOT"]).resolve(strict=True)
    device = Path(os.environ["FLEXKV_DP_SSD_DEVICE"]).resolve(strict=True)
    dev = root.stat().st_dev
    if not root.is_dir() or not device.is_block_device() or device.stat().st_rdev != dev:
        raise RuntimeError("SSD test directory must be on the approved SSD device")
    number = f"{os.major(dev)}:{os.minor(dev)}"
    disk = Path("/sys/dev/block", number).resolve(strict=True)
    if (disk / "partition").exists():
        disk = disk.parent
    if "virtual" in disk.parts or (disk / "queue/rotational").read_text().strip() != "0":
        raise RuntimeError(f"Expected a non-virtual, non-rotating SSD, got {disk}")
    return {"device": number, "ssd_root": str(root), "block_device": str(device)}


class Results:
    def __init__(self, required):
        if not required or len(required) != len(set(required)):
            raise ValueError("Missing or duplicate required case IDs")
        self.cases = {name: {} for name in required}
        self.evidence = {}

    def pytest_runtest_logreport(self, report):
        if report.nodeid not in self.cases:
            return
        result = self.cases[report.nodeid]
        # A non-strict XPASS has a passing outcome but is not a clean pass.
        result[report.when] = "xfail/xpass" if hasattr(report, "wasxfail") else report.outcome
        if report.when == "call" and report.passed:
            for key, value in report.user_properties:
                if key in ("flexkv_dp_service", "flexkv_dp_hardware"):
                    self.evidence[report.nodeid] = json.loads(value)

    def check(self, suite, ssd):
        incomplete = [node for node, result in self.cases.items() if result != PHASES]
        if incomplete:
            raise ValueError("Required tests missing or not passed:\n" + "\n".join(incomplete))
        if suite == "service":
            data = self.evidence["tests/test_dp_lifecycle_service.py::test_shared_server_restart"]
            if not (data["overlap"] is True and data["events"] and data["old_graph"] != data["new_graph"]
                    and data["old_batch"] == data["new_batch"] != data["other_batch"]):
                raise ValueError("Missing service restart evidence")
        if suite == "hardware":
            for node in self.cases:
                data = self.evidence[node]
                count = 2 if node.endswith("[two-dp]") else 1
                sizes = data["verified_bytes"]
                if not (data["device"] == ssd["device"] and data["ssd_root"] == ssd["ssd_root"]
                        and len(data["gpus"]) == count and data["overlap"] is True
                        and len(set(data["put_graphs"])) == count + 1
                        and data["cpu_hits"] == [0] * (2 * (count + 1))
                        and len(data["ssd_hits"]) == len(data["cpu_hits"]) and min(data["ssd_hits"]) > 0
                        and len(sizes) == count + 1 and min(sizes) > 0
                        and all(data["transfer_bytes"][op] == sum(sizes)
                                for op in ("D2H", "H2DISK", "DISK2H", "H2D"))):
                    raise ValueError(f"Incomplete SSD round-trip evidence for {node}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("cpu", "service", "hardware"))
    suite = parser.parse_args().suite
    sha = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    output = Path.cwd() / "dp-reports"
    output.mkdir(exist_ok=True)
    report = output / f"{suite}.json"
    summary = {"sha": sha, "suite": suite, "passed": False}
    # Leave a non-passing record if the outer timeout kills this process.
    report.write_text(json.dumps(summary))
    try:
        if sha != os.environ.get("GITHUB_SHA", sha):
            raise ValueError("Checkout does not match the requested commit")
        results = Results(json.loads(REQUIRED.read_text())[suite])
        summary.update(cases=results.cases, evidence=results.evidence)
        if suite == "hardware":
            summary["ssd"] = approved_ssd()
        summary["modules"] = wheel_modules()
        if suite == "cpu":
            files = [p for p in sorted(TESTS.rglob("test_*.py")) if "pytestmark = pytest.mark.unit" in p.read_text()]
        else:
            files = [TESTS / f"test_dp_lifecycle_{suite}.py"]
        if not files:
            raise ValueError(f"No {suite} test files found")
        print(f"Running {len(files)} {suite} files for {sha}", flush=True)
        args = ["-q", "-p", "no:cacheprovider", "--maxfail=1", "-o", "pythonpath=", "-o", "junit_family=legacy",
                f"--junitxml={output / (suite + '.xml')}", *map(str, files)]
        code = pytest.main(args, plugins=[results])
        results.check(suite, summary.get("ssd"))
        summary["passed"] = code == pytest.ExitCode.OK
        return code
    except (KeyError, ValueError, RuntimeError, OSError) as error:
        summary["error"] = str(error)
        print(f"DP {suite} check failed: {error}", file=sys.stderr)
        return 1
    finally:
        report.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
