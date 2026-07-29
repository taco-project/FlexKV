import flexkv.common.amdgpu_version as amdgpu_version

from flexkv.common.amdgpu_version import (
    AmdgpuVersion,
    MAX_UNSAFE_AMDGPU_VERSION,
    check_amdgpu_driver_version,
    parse_amdgpu_version,
)


class _FakeLogger:
    def __init__(self):
        self.records = []

    def info(self, message, *args):
        self.records.append(("info", message % args))

    def warning(self, message, *args):
        self.records.append(("warning", message % args))

    def error(self, message, *args):
        self.records.append(("error", message % args))


def _version(value):
    parsed = parse_amdgpu_version(value)
    assert parsed is not None
    return AmdgpuVersion(raw=value, parsed=parsed, source="test")


def test_parse_amdgpu_version_accepts_driver_suffix():
    assert parse_amdgpu_version("6.14.14-custom") == (6, 14, 14)
    assert parse_amdgpu_version("AMDGPU driver version: 6.16.13") == (
        6,
        16,
        13,
    )
    assert parse_amdgpu_version(
        "ROCm SMI version: 7.2.0\nAMDGPU driver version: 6.16.13"
    ) == (6, 16, 13)
    assert parse_amdgpu_version("unknown") is None


def test_detect_amdgpu_version_reads_sysfs(monkeypatch, tmp_path):
    version_file = tmp_path / "version"
    version_file.write_text("6.14.14-custom\n", encoding="utf-8")
    monkeypatch.setattr(
        amdgpu_version, "_SYSFS_VERSION_PATHS", (version_file,)
    )
    monkeypatch.setattr(amdgpu_version, "_VERSION_COMMANDS", ())

    detected = amdgpu_version.detect_amdgpu_version()

    assert detected is not None
    assert detected.parsed == (6, 14, 14)
    assert detected.source == str(version_file)


def test_unsupported_threshold_is_inclusive():
    logger = _FakeLogger()
    detected = _version("6.14.14")

    result = check_amdgpu_driver_version(
        logger=logger,
        runtime_is_rocm=True,
        detector=lambda: detected,
    )

    assert result == detected
    assert detected.parsed == MAX_UNSAFE_AMDGPU_VERSION
    assert [level for level, _ in logger.records] == ["error"]
    message = logger.records[0][1]
    assert "status=unsupported" in message
    assert "amdgpu_version=6.14.14" in message
    assert "Layerwise H2D/CE transfers may stall for minutes" in message
    assert "watchdog-driven service exit" in message


def test_version_below_threshold_logs_error():
    logger = _FakeLogger()

    check_amdgpu_driver_version(
        logger=logger,
        runtime_is_rocm=True,
        detector=lambda: _version("6.12.12"),
    )

    assert [level for level, _ in logger.records] == ["error"]


def test_version_above_threshold_logs_pass():
    logger = _FakeLogger()

    check_amdgpu_driver_version(
        logger=logger,
        runtime_is_rocm=True,
        detector=lambda: _version("6.16.13"),
    )

    assert [level for level, _ in logger.records] == ["info"]
    assert "status=pass" in logger.records[0][1]


def test_unknown_rocm_version_warns_about_unverified_risk():
    logger = _FakeLogger()

    result = check_amdgpu_driver_version(
        logger=logger,
        runtime_is_rocm=True,
        detector=lambda: None,
    )

    assert result is None
    assert [level for level, _ in logger.records] == ["warning"]
    assert "risk=driver_compatibility_not_verified" in logger.records[0][1]


def test_non_rocm_runtime_skips_detection_and_logging():
    logger = _FakeLogger()
    detector_called = []

    result = check_amdgpu_driver_version(
        logger=logger,
        runtime_is_rocm=False,
        detector=lambda: detector_called.append(True),
    )

    assert result is None
    assert detector_called == []
    assert logger.records == []
