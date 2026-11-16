"""Launch either supported model with the same wheel and a startup preset."""

import json
import os
from pathlib import Path
import runpy
import sys


def detect_profile(argv):
    selected = os.environ.get("FLEXKV_L2_PROFILE")
    if selected:
        return selected
    model = None
    for index, arg in enumerate(argv):
        if arg in {"--model-path", "--model"} and index + 1 < len(argv):
            model = argv[index + 1]
        elif arg.startswith(("--model-path=", "--model=")):
            model = arg.split("=", 1)[1]
    if model:
        path = Path(model) / "config.json"
        if path.is_file():
            config = json.loads(path.read_text())
            identity = str(config.get("model_type", "")) + " " + " ".join(config.get("architectures", []))
            identity = identity.lower()
            if any(value in identity for value in ["deepseek_v4", "deepseekv4"]):
                return "dsv41"
            if any(value in identity for value in ["hy4", "glm52", "glm_52"]):
                return "glm52"
    raise ValueError("Set FLEXKV_L2_PROFILE=glm52 or dsv41 when model metadata cannot identify the family")


def main():
    from .bootstrap import install

    profile = detect_profile(sys.argv[1:])
    os.environ["FLEXKV_L2_PROFILE"] = profile
    status = install(profile)
    if sys.argv[1:] == ["--print-runtime-config"]:
        print(json.dumps(status, sort_keys=True))
        return
    sys.argv[0] = "sglang.launch_server"
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
