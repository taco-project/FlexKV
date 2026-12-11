# 在 vLLM 中使用 FlexKV

## 🎉 重要更新（2026年3月17日）

**FlexKV 已于 2026 年 3 月 17 日正式合并进入 vLLM 官方主干（PR [#34328](https://github.com/vllm-project/vllm/pull/34328)）。**

从 **vLLM v0.17.2rc0**（commit [`8cb24d3`](https://github.com/vllm-project/vllm/commit/8cb24d3aedb9f431fb15a636a3e11a00262f5991)）起，`FlexKVConnectorV1` 已内置于 vLLM，**无需再手动打 patch**。

> **推荐做法**：安装 vLLM v0.17.2 ~ v0.28.x，或 v0.33.0 并打上[对应 patch](#给-vllm-打-patch)，或使用 [`9b772c3`](https://github.com/vllm-project/vllm/commit/9b772c33503bedbe458bb9a3dc2a45ce93a0e21c) 及之后的 vLLM main。v0.29.0 起各 release 的内置 connector 无法启动 FlexKV，vLLM main 已通过 PR [#70788](https://github.com/vllm-project/vllm/pull/70788) 修复。

---

## 当前版本与 Legacy 版本说明
在 commit [`0290841dce65ae9b036a23d733cf94e47e814934`](https://github.com/taco-project/FlexKV/commit/0290841dce65ae9b036a23d733cf94e47e814934)，我们更新了一个重要功能：
 **FlexKV 从 client-server 模式，变为推理加速引擎（如 vLLM）可直接调用的库函数**，以减少进程间消息传递的开销。
这一变更引发了较大的 API 调整。因此，请注意：

- **版本 >= `1.0.0`**：应使用 **当前版本 API**。
- **版本 == `0.1.0`**：仅支持 **Legacy 版本 API**。

---

## 当前版本（>= 1.0.0）

### 适用版本
- FlexKV >= `1.0.0`
- vLLM `0.17.2` ~ `0.28.x`：内置 FlexKVConnectorV1，无需打 patch，直接使用
- vLLM `0.33.0`：需给内置 FlexKVConnectorV1 打 patch，参见[给 vLLM 打 patch](#给-vllm-打-patch)
- vLLM main [`9b772c3`](https://github.com/vllm-project/vllm/commit/9b772c33503bedbe458bb9a3dc2a45ce93a0e21c) 及之后（PR [#70788](https://github.com/vllm-project/vllm/pull/70788)，nightly `0.35.0rc1.dev201` 及之后；尚未进入任何 release）：内置 FlexKVConnectorV1，无需打 patch

### 配置

#### 示例一：仅启用CPU卸载
使用32GB的CPU内存作为二级缓存。
```bash
unset FLEXKV_CONFIG_PATH
export FLEXKV_CPU_CACHE_GB=32
```
#### 示例二：启用SSD卸载
使用32GB的CPU内存和1T的SSD存储分别作为二级和三级缓存。（假设机器有两个SSD，并分别挂载在/data0和/data1两个路径上。）
```bash
# generate config
cat <<EOF > ./flexkv_config.yml
cpu_cache_gb: 32
ssd_cache_gb: 1024
ssd_cache_dir: /data0/flexkv_ssd/;/data1/flexkv_ssd/
enable_gds: false
EOF
export FLEXKV_CONFIG_PATH="./flexkv_config.yml"
```
#### 示例三：以 radixshmem 作为 CPU 层
CPU 层及其前缀索引由 [radixshmem](../radixshmem/config_zh.md) 的 `radix-server` 承担，每节点一个；CPU 缓存大小由它的 `--data-bytes` 决定，而不是 `cpu_cache_gb`。
```bash
radix-server --name /flexkv --data-bytes 64G
export FLEXKV_ENABLE_RADIXSHMEM=1
```

> 注：`flexkv_config.yml`配置仅为简单示例，选项请参考[`docs/flexkv_config_reference/README_zh.md`](../../docs/flexkv_config_reference/README_zh.md)

### 运行

1. 安装 vLLM，所用版本需要时再打 patch（参见[给 vLLM 打 patch](#给-vllm-打-patch)）
```bash
pip install 'vllm==0.33.0'
# 或 vLLM main：9b772c3 及之后构建的 nightly wheel
pip install -U --pre vllm --extra-index-url https://wheels.vllm.ai/nightly
```

2. 安装 FlexKV
```bash
pip install flexkv  # 或从源码编译：./build.sh
```

3. offline test
```bash
# 将 VLLM_DIR 设置为包含此示例的兼容 vLLM 源码目录。
python "$VLLM_DIR/examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py" --model /path/to/model
```

4. online serving
```bash
VLLM_USE_V1=1 python -m vllm.entrypoints.cli.main serve Qwen3/Qwen3-32B \
     --tensor-parallel-size 8 \
     --trust-remote-code \
     --port 30001 \
     --max-num-seqs 128 \
     --max-num-batched-tokens 8192 \
     --max_model_len 8192 \
     --max-seq-len-to-capture 8192 \
     --gpu-memory-utilization 0.8 \
     --enable-chunked-prefill \
     --enable-prefix-caching \
     --kv-transfer-config \
        '{"kv_connector":"FlexKVConnectorV1","kv_role":"kv_both"}'
```

### 实验性 Layer-wise KV 加载

Layer-wise 加载可让 FlexKV 搬运第 `N+1` 层 KV 的同时，vLLM 计算第 `N`
层，从而在外部 KV 传输位于关键路径时降低 TTFT。

```bash
VLLM_USE_V1=1 python -m vllm.entrypoints.cli.main serve MODEL \
  --kv-transfer-config \
  '{"kv_connector":"FlexKVConnectorV1","kv_role":"kv_both",
"kv_connector_extra_config":{"use_layerwise":true}}'
```

必须设置 `use_layerwise=true`，使 vLLM 选择 PIECEWISE CUDA Graph 模式；
逐层 eventfd 等待无法在完整 CUDA Graph 捕获/回放中正确执行。为保证安全，
仅设置 `FLEXKV_ENABLE_LAYERWISE_TRANSFER=1` 会被 vLLM adapter 忽略。需使用 vLLM main，
或打 vLLM 0.33.0 的 patch。

当前仅对 GET/H2D 做逐层流水；PUT 仍是请求级异步。
当前暂不支持 Context Parallel（`context_parallel_size > 1`），因为 vLLM
运行时 DCP/PCP rank 尚未映射到 FlexKV 的 eventfd 索引空间。该模式也暂不
支持 GDS，因为融合后的 layer-wise graph 使用 CPU/SSD/remote staging，而
不是直接 `DISK2D`。如果某一层在
`FLEXKV_LAYERWISE_WAIT_TIMEOUT_S`（默认 `60` 秒）内未就绪，forward 会失败，
而不是永久卡住。模型的 attention 必须在读每一层之前等待该层加载，否则 FlexKV
拒绝启动；下列模型需再打 `examples/vllm_adaption/` 中 vLLM 0.33.0 的 patch：

| 模型 | patch |
|---|---|
| DeepSeek-V4.1 | `vllm_0_33_0-deepseek-v41-layerwise.patch` |
| DeepSeek-V3.2、GLM-5.x（`GlmMoeDsaForCausalLM`，如 GLM-5.3） | `vllm_0_33_0-deepseek-v32-layerwise.patch` |

vLLM main 一直在变，FlexKV 不提供它的 layer-wise patch；请参考 0.33.0 的 patch，在所用 main
的模型代码中做同样的改动：attention 读某层 KV cache 之前，先调用 connector 的 `wait_for_layer_load`。

### 给 vLLM 打 patch

vLLM 0.33.0 需打 `examples/vllm_adaption/vllm_0_33_0-flexkv-connector.patch`；
vLLM main 自 `9b772c3` 起已内置这些改动。

```bash
cd vllm
# 先设置 FLEXKV_DIR。
PATCH_FILE=vllm_0_33_0-flexkv-connector.patch
git apply "$FLEXKV_DIR/examples/vllm_adaption/$PATCH_FILE"
pip install -e .
```

0.33.0 的 patch 与 vLLM main 的内置 connector 一样，让 connector 把 vLLM 的 `KVCacheConfig` 传给 FlexKV，
并转发缓存清空、sleep/wake 和逐层加载；还让 connector 支持 vLLM 的 hybrid KV cache
manager（DeepSeek-V4.1 需要）。加 `--no-swa-bounded-replay` 时，FlexKV 还会在每个 prompt
和每个回答的最后一个 block 边界处存下滑动窗口 KV，多轮对话的下一轮可以命中到上一轮回答的末尾；
若再给 vLLM 加 `--prefix-cache-retention-interval N`（N > 0），还会在 token 位置为 N 的整数倍处存：
decode 阶段每到一个这样的位置就存一份；prefill 由 vLLM 分块计算，一个分块跨过一个或多个这样的位置时，
只在其中最靠后的那个位置存一份。从 FlexKV 命中时，命中只能停在存有窗口的位置，该位置之后即使还缓存着
Full KV 也要重新计算。FlexKV 配置中的 `swa.num_cpu_slots`（默认 1024）与 `swa.num_ssd_slots`
决定 CPU、SSD 层各保留多少份窗口。
FlexKV 所存各层的 page 大小可以不同：所有 TP rank 的 page 相同时（MLA，或 vLLM 的
`kv_tp_replicas` 如此判定），CPU/SSD block 只存一份；否则（如 head 被 TP 切分的
GQA/MHA）每个 TP rank 各存一份。在 vLLM main 上，connector 还会关闭 vLLM 的 extensible
KV cache，因为 FlexKV 的传输引擎经 CUDA IPC 打开 KV cache。patch 也可以直接打到已安装的
wheel 上：
```bash
cd "$(python -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"
git apply --include='vllm/*' "$FLEXKV_DIR/examples/vllm_adaption/$PATCH_FILE"
```

在 vLLM main 上或打了 0.33.0 的 patch 后，FlexKV 加载失败会作为 failed receive 报给 vLLM，由 vLLM 按
`kv_load_failure_policy` 处理：默认（`"fail"`）该请求以错误结束；设为 `"recompute"`
则 vLLM 不经 FlexKV 重算该请求。在 `--kv-transfer-config` 里设置，例如
`'{"kv_connector":"FlexKVConnectorV1","kv_role":"kv_both","kv_load_failure_policy":"recompute"}'`。
layer-wise 加载失败则会让该次 forward 失败（见上文）。

FlexKV 还在把已结束请求的 KV 从 GPU block 拷出时，vLLM 缺 block 会等这些 block 释放，
而不是抢占运行中的请求；最早的一次拷贝超过 `FLEXKV_PENDING_FREE_WAIT_S` 秒（默认 `5`，
设为 `0` 则不等）后就不再等待。
