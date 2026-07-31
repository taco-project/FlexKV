"""Best-effort AMDGPU driver version check for ROCm deployments."""

import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence, Tuple

import torch

from flexkv.common.debug import FlexkvLogger, flexkv_logger


MAX_UNSAFE_AMDGPU_VERSION = (6, 14, 14)
MAX_UNSAFE_AMDGPU_VERSION_TEXT = "6.14.14"

_VERSION_PATTERN = re.compile(r"(?<!\d)(\d+)\.(\d+)\.(\d+)(?!\d)")
_LABELED_VERSION_PATTERN = re.compile(
    r"(?:amdgpu\s+)?driver(?:\s+version)?[^0-9]{0,32}"
    r"(\d+)\.(\d+)\.(\d+)(?!\d)",
    re.IGNORECASE,
)
_SYSFS_VERSION_PATHS = (
    Path("/sys/module/amdgpu/version"),
)
_VERSION_COMMANDS = (
    ("modinfo", "-F", "version", "amdgpu"),
    ("/sbin/modinfo", "-F", "version", "amdgpu"),
    ("/usr/sbin/modinfo", "-F", "version", "amdgpu"),
    ("rocm-smi", "--showdriverversion"),
    ("/opt/rocm/bin/rocm-smi", "--showdriverversion"),
    ("amd-smi", "static", "--driver"),
    ("/opt/rocm/bin/amd-smi", "static", "--driver"),
)

_check_lock = threading.Lock()
_check_complete = False


class AmdgpuVersion(NamedTuple):
    raw: str
    parsed: Tuple[int, int, int]
    source: str


def parse_amdgpu_version(value: str) -> Optional[Tuple[int, int, int]]:
    """Extract the first semantic three-component version from *value*."""
    # CLI output may include its own tool version before the AMDGPU driver
    # version. Prefer an explicitly labelled driver value when available.
    match = _LABELED_VERSION_PATTERN.search(value)
    if match is None:
        match = _VERSION_PATTERN.search(value)
    if match is None:
        return None
    return tuple(int(component) for component in match.groups())


def _read_version_file(path: Path) -> Optional[AmdgpuVersion]:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    parsed = parse_amdgpu_version(raw)
    if parsed is None:
        return None
    return AmdgpuVersion(raw=raw, parsed=parsed, source=str(path))


def _run_version_command(command: Sequence[str]) -> Optional[AmdgpuVersion]:
    if shutil.which(command[0]) is None:
        return None
    try:
        result = subprocess.run(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,  # noqa: UP021 (Python 3.6 support)
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    raw = result.stdout.strip()
    parsed = parse_amdgpu_version(raw)
    if parsed is None:
        return None
    return AmdgpuVersion(
        raw=raw,
        parsed=parsed,
        source="command:" + command[0],
    )


def detect_amdgpu_version() -> Optional[AmdgpuVersion]:
    """Read the host AMDGPU kernel driver version without failing startup."""
    for path in _SYSFS_VERSION_PATHS:
        version = _read_version_file(path)
        if version is not None:
            return version
    for command in _VERSION_COMMANDS:
        version = _run_version_command(command)
        if version is not None:
            return version
    return None


def check_amdgpu_driver_version(
    logger: FlexkvLogger = flexkv_logger,
    runtime_is_rocm: Optional[bool] = None,
    detector: Callable[[], Optional[AmdgpuVersion]] = detect_amdgpu_version,
) -> Optional[AmdgpuVersion]:
    """Log the AMDGPU compatibility result and return the detected version.

    The check is diagnostic only: an unsupported or unknown version does not
    abort FlexKV startup.
    """
    if runtime_is_rocm is None:
        runtime_is_rocm = bool(getattr(torch.version, "hip", None))
    if not runtime_is_rocm:
        return None

    version = detector()
    if version is None:
        logger.warning(
            "[FlexKV-PLATFORM] operation=amdgpu_driver_check act=startup "
            "status=unknown threshold=>%s "
            "risk=driver_compatibility_not_verified "
            "AMDGPU kernel driver version could not be detected; expose "
            "/sys/module/amdgpu/version or install modinfo/rocm-smi, then "
            "verify the driver/firmware fingerprint before production.",
            MAX_UNSAFE_AMDGPU_VERSION_TEXT,
        )
        return None

    normalized = ".".join(str(component) for component in version.parsed)
    if version.parsed <= MAX_UNSAFE_AMDGPU_VERSION:
        logger.error(
            "[FlexKV-PLATFORM] operation=amdgpu_driver_check act=startup "
            "status=unsupported amdgpu_version=%s unsafe_max=%s source=%s "
            "risk=layerwise_h2d_ce_stall_health_timeout_watchdog_exit "
            "AMDGPU driver %s is at or below the unsupported threshold. "
            "Under sustained FlexKV load, Layerwise H2D/CE transfers may "
            "stall for minutes, make health checks fail, and trigger a "
            "watchdog-driven service exit. Upgrade the AMD driver/firmware "
            "stack above %s and complete long-pressure validation before "
            "production.",
            normalized,
            MAX_UNSAFE_AMDGPU_VERSION_TEXT,
            version.source,
            normalized,
            MAX_UNSAFE_AMDGPU_VERSION_TEXT,
        )
    else:
        logger.info(
            "[FlexKV-PLATFORM] operation=amdgpu_driver_check act=startup "
            "status=pass amdgpu_version=%s unsafe_max=%s source=%s",
            normalized,
            MAX_UNSAFE_AMDGPU_VERSION_TEXT,
            version.source,
        )
    return version


def log_amdgpu_driver_version_once() -> Optional[AmdgpuVersion]:
    """Run the ROCm version check at most once in each process."""
    global _check_complete

    if not bool(getattr(torch.version, "hip", None)):
        return None
    with _check_lock:
        if _check_complete:
            return None
        _check_complete = True
    return check_amdgpu_driver_version(runtime_is_rocm=True)
