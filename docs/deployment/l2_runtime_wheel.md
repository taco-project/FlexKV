# Shared ROCm L2 wheel

One FlexKV wheel supports GLM52 and DeepSeek V4.1 Flash. Both measured images
use CPython 3.12, PyTorch 2.11.0 + ROCm 7.2 and Linux x86_64. The delivery
preserves the measured native `c_ext.so`; its SHA256 and the Python source
commit are recorded in `flexkv/_l2_wheel_build.json` and the delivery lock.

The model geometries use the same connector and transfer implementation.
Startup presets retain the optimizations selected for each model. The Flash
task-owner candidates were not retained on GLM52, so enabling every Flash
runtime option on that model is not the accepted configuration.

## Install

Install the wheel into the Python environment used by every SGLang worker:

```bash
python3 -m pip install --no-deps --force-reinstall "$FLEXKV_WHEEL"
python3 -c 'import importlib.metadata, flexkv; print(importlib.metadata.version("flexkv"), flexkv.__file__)'
```

Remove any older FlexKV source checkout from `PYTHONPATH`. Keep the existing
SGLang and AITER paths, model weights, TP/CP, MTP and TBO configuration.

The accompanying deployment bundle supplies a hash-checked SGLang companion
installer and two environment presets:

```bash
# GLM52 r22-3
python3 apply_sglang_companion.py --profile glm52 --sglang-python /opt/sglang/python
source glm52.env

# DeepSeek V4.1 Flash, experiment-bs64-final-candidates-v1 adaptation
python3 apply_sglang_companion.py --profile dsv41 --sglang-python /sgl-workspace/sglang/python
source dsv41.env
```

Choose the matching pair, then run the existing SGLang launch command. The
opt-in `.pth` bootstrap is loaded in spawned Python workers as well as the
parent. It does not enable test control endpoints, synthetic requests, poison
checks, traces, file selectors or an alternative model backend.

To inspect the selected preset without starting a model:

```bash
python3 -m flexkv.integration.sglang.l2_runtime.launch --print-runtime-config
```

`FLEXKV_L2_PROFILE=glm52` retains the SGLang whole-tail admission optimization
and leaves the Flash runtime hooks off. `FLEXKV_L2_PROFILE=dsv41` enables the
accepted owned mapping snapshots, compact lookup metadata, task-owner handoff,
replicated idle/completion receipts and batched store enqueue. Feature values
are fixed when the process starts; changing environment variables is not a
live reconfiguration interface.

The Flash preset was evaluated for CPU-only L2. It rejects remote/SSD cache
configuration before starting the engine. The underlying SDK retains its L3
support when this optional preset is disabled; this wheel handoff does not
add a new L3 acceptance result.

## Source integration

Merge the Flash adaptation [#42](https://github.com/taco-project/FlexKV-internal/pull/42)
first. Then change the performance [#44](https://github.com/taco-project/FlexKV-internal/pull/44)
base to `master` and merge it. The already-merged draft-cache [#43](https://github.com/taco-project/FlexKV-internal/pull/43)
is preserved in both branches. No merge is performed by the build tool.

The Flash SGLang adaptation/performance MRs are
[!83](https://git.woa.com/taco/sglang/-/merge_requests/83) and
[!84](https://git.woa.com/taco/sglang/-/merge_requests/84). The companion bundle
contains the additional measured aligned-restore changes for that source
snapshot and the separate r22-3 tail-admission patch. Installing a FlexKV wheel
alone does not add those scheduler/allocator changes to SGLang.

## Build and validation boundary

`tools/build_validated_runtime_wheel.py --native PATH --output DIR` packs the
current Python source with the explicitly supplied ELF. It does not rebuild
or relabel a different native library as the measured artifact. A normal
source build also includes the worker bootstrap; runtime helper modules stay
as Python source so the SGLang compatibility layer can inspect the paired
adapter where needed.

The delivery lock distinguishes source/CPU and real multi-rank Gloo checks,
installed-wheel import/spawn checks, earlier GPU model measurements and work
that was not rerun after consolidation. Earlier short-run performance figures
are specific to their recorded source, model and workload; they are not a new
full-model acceptance result for the consolidated wheel.
