"""CPU-only checks for reversible packaging; these do not validate HSA copies."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "hsa_experiment_install", Path(__file__).with_name("install.py"))
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)
WORKER = Path(__file__).resolve().parents[2] / "flexkv/transfer/layerwise.py"
MEASURED_WORKER_SHA256 = INSTALLER.BASE_SHA256


class PackagingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.target = self.root / "layerwise.py"
        # Packaging mechanics use a fixture trust anchor. The native worker no
        # longer matches the historical prototype, and must remain rejected.
        self.original = b"import os\n# packaging fixture\n"
        trust_anchor = patch.object(INSTALLER, 'BASE_SHA256', INSTALLER.sha(self.original))
        trust_anchor.start()
        self.addCleanup(trust_anchor.stop)
        self.target.write_bytes(self.original)
        self.module = self.root / "hsa_layerwise.py"
        self.module.write_text("# test fixture only\n")
        self.module.with_name("libhsa_layerwise.so").touch()
        self.backup = self.root / "backup"

    def test_round_trip_and_double_install_rejected(self):
        INSTALLER.install(self.target, self.backup, self.module)
        candidate = self.target.read_bytes()
        self.assertIn(b'TASK_HSA_LAYERWISE', candidate)
        compile(candidate, str(self.target), "exec")
        with self.assertRaises(ValueError):
            INSTALLER.install(self.target, self.root / "second", self.module)
        self.assertEqual(self.target.read_bytes(), candidate)
        INSTALLER.restore(self.target, self.backup)
        self.assertEqual(self.target.read_bytes(), self.original)

    def test_restore_preserves_later_edits(self):
        INSTALLER.install(self.target, self.backup, self.module)
        changed = self.target.read_bytes() + b"\n# another change\n"
        self.target.write_bytes(changed)
        with self.assertRaises(ValueError):
            INSTALLER.restore(self.target, self.backup)
        self.assertEqual(self.target.read_bytes(), changed)

    def test_corrupt_backup_is_rejected(self):
        INSTALLER.install(self.target, self.backup, self.module)
        candidate = self.target.read_bytes()
        (self.backup / "layerwise.py").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            INSTALLER.restore(self.target, self.backup)
        self.assertEqual(self.target.read_bytes(), candidate)

    def test_native_worker_is_not_a_historical_install_target(self):
        current = WORKER.read_bytes()
        self.target.write_bytes(current)
        with patch.object(INSTALLER, 'BASE_SHA256', MEASURED_WORKER_SHA256):
            with self.assertRaises(ValueError):
                INSTALLER.install(self.target, self.backup, self.module)
        self.assertEqual(self.target.read_bytes(), current)
        self.assertFalse(self.backup.exists())


if __name__ == "__main__":
    unittest.main()
