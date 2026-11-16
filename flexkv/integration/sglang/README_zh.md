# 在 SGLang 中使用 FlexKV

[English](README.md)

## 版本兼容性

SGLang 目前有两条不同的 FlexKV 集成路径，请根据模型选择。

> 状态最后确认日期：2026 年 8 月 26 日。

| 使用场景 | SGLang 版本 | 是否需要 patch |
| --- | --- | --- |
| 普通模型 | SGLang `v0.5.16` 及以上版本，或较新的 `main` | 不需要 |
| DeepSeek V4 | SGLang PR [#31781](https://github.com/sgl-project/sglang/pull/31781) 及其 [radix restore 后续修复](https://github.com/XingLiu1/sglang/pull/3)，固定到 commit [`2764e91`](https://github.com/XingLiu1/sglang/commit/2764e9198ec258a26be89bea633d432d18a5f926) | 不需要本地 patch；使用指定的 SGLang commit |

### 普通模型：直接使用 SGLang 官方版本

基础 FlexKV 集成已通过
[sglang#29701](https://github.com/sgl-project/sglang/pull/29701) 合入 SGLang
官方主干，并从 SGLang `v0.5.16` 开始随版本发布。使用这些版本时，**不要**再应用
`sglang_flexkv_connector.patch`。

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git checkout v0.5.16  # 也可以使用更新的正式版本或 main
```

### DeepSeek V4：固定使用尚未合入的 SGLang 适配

FlexKV 侧的 DeepSeek V4 支持已经通过
[FlexKV#225](https://github.com/taco-project/FlexKV/pull/225) 合入 FlexKV
`main`，但配套的 SGLang 适配**尚未合入**官方主干。在
[sglang#31781](https://github.com/sgl-project/sglang/pull/31781) 合入之前，不要只使用
SGLang 正式版本或 `main`，而应拉取该 PR 并固定到下面的 commit：

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git fetch origin pull/31781/head
git remote add xingliu https://github.com/XingLiu1/sglang.git
git fetch xingliu fix/flexkv-radix-restore-ownership
git checkout -b flexkv-dsv4 2764e9198ec258a26be89bea633d432d18a5f926
```

该后续修复会让 layerwise restore 的所有权一直保留在已 admission 的请求上，直到正常的
cache completion；避免在 admission 前的 prefix lookup 阶段把 GPU slot 挂入 radix tree，
从而防止相同 prefix 的并发请求留下失效但仍可被驱逐的叶子节点。与当前固定 commit
功能一致的格式化前版本已在 MI308X 通过针对性单测，最终 pin 只补充 Black 格式化；它的
前一候选还通过了 Day 675 缩小规模和全量崩溃验证。两者仅
相差通用 `radix_cache.py` 中一处纯防御校验，该改动在最终 review 时已移除，移除后未重复
执行全量回放。

同时使用当前 public FlexKV `main`，或者在本次 SGLang 集成同步合入后使用 internal 分支：

```bash
git clone https://github.com/taco-project/FlexKV-internal.git
cd FlexKV-internal
git checkout master
```

该 PR 仍在开发中，更新固定的 SGLang commit 前请先检查 PR 状态。这个 commit
暂不支持 DeepSeek V4 unified-KV layout 和 `--enable-hisparse`。

## 启动方式

安装 SGLang 和 FlexKV 后，先创建 FlexKV 配置文件。例如：

```yaml
# flexkv_config.yaml
cpu_cache_gb: 16
```

使用 SGLang 内置的 FlexKV backend 启动服务：

```bash
python -m sglang.launch_server \
  --model-path <model> \
  --enable-flexkv \
  --flexkv-config-file /path/to/flexkv_config.yaml \
  # ... 其他 SGLang 参数
```

也可以使用等价的显式参数 `--radix-cache-backend flexkv`。更详细的配置和验证方法请参考
SGLang 官方的
[`flexkv/README.md`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/flexkv/README.md)。

## 集成边界

FlexKV connector 的核心逻辑（`FlexKVComm` 和 `FlexKVConnector`）位于本目录：

| 文件 | 职责 |
|------|------|
| `comm.py` | 3-axis（PP × CP × TP）跨 rank 通信层 |
| `connector.py` | `FlexKVConnector`，封装 `KVManager` 供 SGLang 调用 |

SGLang 侧的 `storage/flexkv/__init__.py` 通过 `importlib` 从 `flexkv.integration.sglang.connector`
动态加载 connector，后续 FlexKV 逻辑改动通常只需更新 FlexKV 仓库。

设置环境变量 `FLEXKV_ENABLE_COLLECTIVE_SYNC=0` 可禁用跨 rank 同步（scatter/barrier/all_reduce），
在不使用 Pipeline Parallelism (PP) 的部署中关闭可减少同步开销、提升性能。

## 关于本目录中的 patch

`sglang_flexkv_connector.patch` 仅作为 FlexKV 尚未合入 SGLang 主干前的历史参考保留。
受支持的 SGLang 正式版本不需要它，上述 DeepSeek V4 路径也不能使用它。

## DSA layer split（CP 按层切分）

当 SGLang 使用 `--enable-dsa-cache-layer-split` 时，GPU KV 已经按原始
`layer_id % CP` 分配 owner。FlexKV 自动选择按层 owner 传输：D2H 从 owner
读取整页，H2D 只写回 owner；CP rank 的注册身份和同步保持完整。

Index-K 根据 `skip_topk_layers` 只注册活跃层，并保留原始 layer id。
非 owner 的空 buffer 通过空句柄传递，不导出无效 IPC，也不复用前一层。
该模式固定使用活跃 Index-K 布局，不受普通 CP 的
`FLEXKV_DEDUP_INDEXER_GROUP` 开关影响。CPU block 仍包含全模型的一份 KV。

当前支持单节点、PP=1、attention TP=1 的 CP 拓扑，例如 SGLang TP4/CP4
或 TP8/CP8。要求单头 combined KV 和 CPU 中转；混合 attention TP × CP、
多节点、PP、GDS/NIXL 和 `all_write` 会在注册前报错。须同时更新 Python
包与原生 `c_ext`；旧扩展会明确要求重新编译。

SGLang 还必须包含 DSA layer split 与本版本 FlexKV connector 的接入。
启动参数示例（其他模型/平台参数沿用对应 SGLang 配置）：

```bash
FLEXKV_ENABLE_LAYERWISE_TRANSFER=1 \
python -m sglang.launch_server \
  --model-path /path/to/model \
  --tp 8 --attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave \
  --enable-dsa-cache-layer-split --disable-cuda-graph \
  --enable-flexkv --flexkv-config-file /path/to/flexkv.yaml
```

跨进程 GPU 验证：`tests/test_dsa_layer_split_roundtrip.py` 覆盖 CP2/4/8、
CE/SM、普通/逐层恢复及 hostfunc/polling 通知；核对 CPU 完整 block、清空
GPU 后的主 KV/Index-K 恢复，以及所有 rank 每层恰好一次通知。
此测试不替代目标模型精度、性能或生产验收。

### 预取字节额度

保留 `prefetch_max_pinned_bytes` 作为唯一的可调驻留额度入口，默认
**137438953472 字节（128 GiB）**。对应已有环境变量是
`FLEXKV_PREFETCH_MAX_PINNED_BYTES`。显式配置优先；旧文件中写了 2 GiB，
就仍按 2 GiB 生效，需删除旧值或更新到期望额度。不增加固定 K 或第二套额度参数。

有效额度为：

```text
min(prefetch_max_pinned_bytes,
    max(0, floor(实际 Full-KV L2 block 数 / 2) - 1) × 物理 block 字节数)
```

先将 L2 一半容量向下取整到完整 block，再减一个 block，为前台保留余量。
后端 planner 和配套 SGLang 窗口共用 `resolve_prefetch_budget`；压缩层组、
已注册 SWA/state snapshot 和 all_write 副本均计入额度，不额外分配内存。

SGLang 默认使用 `timeout`，上面的示例也显式选择该策略；直接调用的
`PrefetchOptions` 保留 `wait_complete` API 默认值。
整个后端池共用 pin/reservation 账本，在飞数据及已完成未消费结果持续占额度。
在飞 staging 并发限额独立生效，完成块转入 pin 额度后，后续窗口可以继续填充。
取消仍需 drain，H2D 源数据由原有 GET 引用保护，Full/SWA allocator 继续施加物理背压。
