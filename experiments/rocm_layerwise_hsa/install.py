"""Install a reversible, explicit hook into the measured v4 worker.

Stop the experiment's workers first. This does not install a production backend
or restart a service. The experiment directory must remain available to workers.
"""
import argparse
import hashlib
import json
from pathlib import Path

BASE_SHA256 = "2a223eff208e759a31cb07c44fc577fcf5257fcf7cdcc2df564bcf1cee9f9526"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def install(target, backup_dir, module=None):
    target = Path(target).resolve()
    backup_dir = Path(backup_dir).resolve()
    module = Path(module or Path(__file__).with_name("hsa_layerwise.py")).resolve()
    original = target.read_bytes()
    if sha(original) != BASE_SHA256:
        raise ValueError("Target is not the measured v4 worker; refusing to patch")
    if not module.is_file() or not module.with_name("libhsa_layerwise.so").is_file():
        raise ValueError("Build the HSA library next to hsa_layerwise.py first")
    # A new directory prevents overwriting another installation's recovery data.
    backup_dir.mkdir(parents=True, exist_ok=False)
    hook = f'''
# Explicit experimental hook; no change unless both TASK switches are enabled.
if os.environ.get("TASK_HSA_LAYERWISE") == "1":
    import importlib.util as _task_importlib
    _task_spec = _task_importlib.spec_from_file_location(
        "task_hsa_layerwise", {str(module)!r})
    _task_module = _task_importlib.module_from_spec(_task_spec)
    _task_spec.loader.exec_module(_task_module)
    _task_module.install()
'''.encode()
    candidate = original + hook
    (backup_dir / "layerwise.py").write_bytes(original)
    (backup_dir / "manifest.json").write_text(json.dumps({
        "target": str(target), "before": sha(original), "after": sha(candidate),
        "module": str(module),
    }, indent=2) + "\n")
    target.write_bytes(candidate)


def restore(target, backup_dir):
    target = Path(target).resolve()
    backup_dir = Path(backup_dir).resolve()
    record = json.loads((backup_dir / "manifest.json").read_text())
    original = (backup_dir / "layerwise.py").read_bytes()
    if (record["target"] != str(target) or sha(original) != record["before"]
            or sha(target.read_bytes()) != record["after"]):
        raise ValueError("Target/backup changed; refusing to overwrite unrelated edits")
    target.write_bytes(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["install", "restore"])
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args()
    {"install": install, "restore": restore}[args.mode](args.target, args.backup_dir)
    print(json.dumps({"mode": args.mode, "target_sha256": sha(args.target.read_bytes())}))
