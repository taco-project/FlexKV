# Native SGLang / FlexKV L2 delivery

One wheel supports GLM52 (HY4 r22-3) and DeepSeek V4.1 Flash on Linux x86_64,
CPython 3.12, PyTorch 2.11.0 + ROCm 7.2. The validated `c_ext.so` is preserved;
its SHA256 and the Python source commit are recorded in `flexkv/_l2_wheel_build.json`.

## Installation

```bash
python3 -m pip install --no-deps --force-reinstall "$FLEXKV_WHEEL"
```

Use the paired SGLang source revisions in the delivery lock. Remove old FlexKV
checkouts from `PYTHONPATH`; keep the model, AITER, TP/CP, MTP and TBO settings.
Start SGLang with its existing command. There is no launcher, `.pth` bootstrap,
import hook, method replacement or source rewriting in this wheel.

Set `FLEXKV_L2_PROFILE=glm52` for the accepted GLM52 whole-tail admission default.
Its scheduler implementation belongs to SGLang and can be explicitly disabled
with `FLEXKV_WHOLE_RESTORE_TAIL=0`. Flash-only task-owner candidates stay disabled.

Set `FLEXKV_L2_PROFILE=dsv41` for the accepted Flash defaults. CPU slot snapshots,
request-wire work state and scheduler scopes belong to SGLang. Owned mapping
receipts, async task ownership, completion accounting, compact lookup and batched
enqueue belong to FlexKV. Both sides call these implementations directly.
Feature switches are read at process/connector initialization; there are no live
file selectors. To inspect the SDK settings:

```bash
python3 -c 'from flexkv.integration.sglang.l2_config import configuration; print(configuration())'
```

The Flash async CPU-L2 preset rejects SSD/remote/Mooncake configuration before
engine workers start. The underlying SDK still supports L3 when that preset is
disabled. This delivery does not establish new L3 or full-model performance results.

## Merge order

FlexKV [#42](https://github.com/taco-project/FlexKV-internal/pull/42) (Flash),
[#43](https://github.com/taco-project/FlexKV-internal/pull/43) (MTP), and
[#45](https://github.com/taco-project/FlexKV-internal/pull/45) (prefetch) are already
merged into `master`. Merge [#46](https://github.com/taco-project/FlexKV-internal/pull/46)
for the native shared L2 implementation and removal of the old startup hooks.

For `sglang-internal`, merge MTP !110, whole-tail !114, then prefetch !109.
For `taco/sglang`, merge Flash adaptation !83, native L2 !84, MTP !85,
then prefetch !86. The final wheel must be paired with the corresponding final
SGLang revision; installing it alone does not add scheduler or allocator changes.

## Validation boundary

`tools/build_validated_runtime_wheel.py --native PATH --output DIR` packages the
current Python source with the explicitly supplied ELF, without recompiling it.
The delivery records CPU lifecycle regressions, real multi-rank Gloo protocol
checks, installed-wheel imports and spawned workers separately from historical
GPU model measurements. No full-model GPU performance claim follows from CPU tests.
