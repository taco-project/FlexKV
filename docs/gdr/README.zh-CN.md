# GDR GPU/CPU 传输

[English](README.md) · [Mapped 后端安装指南](README-mapped.md)

GDR 是可选功能，**默认关闭**。runtime 由 `RegionBatchGroup` 管理，不依赖进程级全局 verbs 引擎。配置位于 `flexkv/common/gdr_config.py`，owner 注册与 lease 位于 `flexkv/transfer/gdr_owner.py`，原生传输代码位于 `csrc/gdr/`。传输统一使用 `kv_dim` 和 tensor stride，不依赖模型专用分支。

## 编译与安装

**构建、导入 torch 或启动服务前，先加载部署方维护的外部运行环境脚本**，例如 `source /path/to/runtime-env.sh`。设备可见性、驱动/peer-memory 准备和动态库路径属于部署配置，仓库不会代设。

`FLEXKV_GDR_BACKEND=auto|native|mapped` 是**构建时**后端选择：

| 后端 | 要求与注册方式 |
|---|---|
| `native` | NVIDIA CUDA >= 11.3、可用的 GPU peer-memory 注册和 RDMA 写可见性支持；注册 owner 的设备 allocation，设置 SYNC_MEMOPS。 |
| `mapped` | `FLEXKV_ENABLE_KERNEL_TRANSFER=0`，且兼容运行时提供可供 verbs 注册的 `hostPointer` peer mapping；它不是 host staging buffer。 |
| `auto` | kernel transfer 开启时选择 `native`，否则选择 `mapped`；不探测已安装的运行时包。 |

native 构建需要项目的 Python/构建依赖、CUDA 工具链、CMake、liburing 和 rdma-core 开发头文件/库（例如 `libibverbs-dev`）。GPU peer-memory 支持（例如 `nvidia-peermem`）及足够的 memlock 必须可用。在仓库根目录执行：

```bash
source /path/to/runtime-env.sh
git submodule update --init --recursive
# setup.py 使用 build/include 和 build/lib。
cmake -S . -B build -DFLEXKV_ENABLE_MONITORING=OFF
cmake --build build -j
FLEXKV_ENABLE_METRICS=0 FLEXKV_ENABLE_GDR=1 \
FLEXKV_ENABLE_KERNEL_TRANSFER=1 FLEXKV_GDR_BACKEND=native \
python -m pip install -v --no-build-isolation -e .
python -c 'from flexkv import c_ext; print(c_ext.__file__); print("GDR compiled:", c_ext.gdr_compiled())'
```

host-only 安装见 [mapped 指南](README-mapped.md)。未设置 `FLEXKV_ENABLE_GDR=1` 时，扩展不链接 libibverbs。编译支持不等于运行时启用，`gdr_compiled()` 也不是硬件正确性检查。

## 运行时配置

参考 [SGLang YAML 示例](../../examples/sglang_adaption/flexkv_mapped_gdr.yml)，按部署情况调整 cache 容量和后端设置。示例两方向均为 `path: gdr`，但允许初始化失败回退 CE；**解析器默认值**则是 `enabled: false`、`path: auto`、`selector: avgbytes`、`on_init_failure: original`。

H2D 和 D2H 独立配置：

| 方向的 `path` | 行为 |
|---|---|
| `original` | 保留原有 `use_ce_transfer_*` 判断和 CE 子路径逻辑。 |
| `ce` | 使用现有 CE 后端，包括其 gather/segment 逻辑。 |
| `kernel` | 使用现有 SM 拷贝 kernel；host-only 构建不可用。 |
| `gdr` | 强制选择 GDR，跳过性能阈值，但仍遵守初始化失败策略。 |
| `auto` | 用当前方向的 selector 判断；未选中 GDR 时使用 `original`。 |

`auto` 下，`avgbytes` 要求平均连续 segment 字节数**严格小于** `gdr_when_ce_avg_bytes_below`（默认 524288），且 block fragment 字节数**不大于** `gdr_max_block_fragment_bytes`（默认 131072）。`segments` 则要求 segment 数至少为 `segment_threshold`（默认 8），同时满足相同的 fragment 上限。这些是经验规则，不是通用带宽交叉点，也不表示等待更多数据到达。

其他设置：

- `use_dedicated_gdr_thread` 在 Python 和 C++ 中均默认 **false**。开启后每块本地 GPU 增加一个常驻执行线程，不保证性能提升。
- `qp_count` 默认 4，范围 1–16。`d2h.read_depth` 默认 16，允许 0 或不大于 128 的 2 次幂；0 表示使用设备支持的最大 2 次幂，上限仍为 128。
- `nic_names: []` 按 PCI 拓扑选择 active NIC。显式列表按进程可见的逻辑 GPU 顺序填写，不能把 GPU 和 NIC 编号视为一一对应。
- H2D **不合并请求**，保持 layerwise counter。`d2h.batch_requests` 默认 1（关闭），范围 1–64；`d2h.max_batch_blocks` 默认 8192。只合并已经收到的请求，不等候凑批、不拆单个请求，并保留 pool 和目标重叠边界。原始 operation ID/结果保持独立。合并之后，`auto` 仍可能选择原后端。
- `diagnostics.summary`、`timing`、`probe` 默认 false；只在单独诊断运行中开启。查看 INFO 诊断需设置 `FLEXKV_LOG_LEVEL=INFO`。

### Shared-KV D2H 与逐层 H2D

`d2h.auto_layer_parallel: true` 是默认值。对于默认 sharded 所有权的 shared-KV 请求，自动按层分工要求所有 rank 的 direct endpoint 可用、各 rank 的 chunk 大小相同，且去掉 byte sharding 后的完整 chunk 仍选择 GDR。显式 CE/kernel、H2D、非 shared KV 或存在不可用 rank 时保持原所有权。完整 chunk 的检查避免 fallback 后混用按字节和按层分工。

设置 `d2h.auto_layer_parallel: false` 可保留调用方所有权。显式设置 `FLEXKV_KV_SHARED_ACROSS_RANKS_MODE` 也会关闭自动覆盖；其中 `layer_parallel` 适用于相同 KV 副本，不适用于 head-sharded KV。它与 `FLEXKV_ENABLE_LAYERWISE_TRANSFER=1` 独立：后者控制 H2D GET 逐层搬运，必须在启动 Python/SGLang 前设置，不能用 YAML 同名字段替代。

## 所有权、可见性与错误边界

实际分配进程 owner 注册**原始 KV storage**，通过现有 tensor handle 导出地址/rkey。worker 建立自己的 sender QP，与 owner target QP 连接，将导入地址转换到 owner 地址，**绝不注册导入的 CUDA IPC alias**。H2D WRITE 直接写最终 KV，D2H READ 直接读最终 KV；没有 GPU payload staging、gather/scatter kernel 或额外 GPU 内 payload 拷贝。NIC 访问仍占用 PCIe/HBM 带宽。

owner 握手核对 GPU PCI 标识、NIC、端口、GID、MTU 和 READ depth。tensor 在注册期间保持存活。worker 先排空并销毁 sender 资源，再关闭 lease 或释放导入映射/host 注册。暂停 GPU 时先等待 worker barrier，再关闭 owner MR，最后释放导出的 VMM handle；恢复时创建新 endpoint 和映射。仍有 MR 的存活 allocation 不会被自动淘汰。

调用方必须保留三条顺序边界：

1. **H2D write-after-read：** 提交前，目标 block 必须已无 reader。worker 本地 stream event 无法同步另一个进程的计算，也无法阻挡 NIC；必须由 allocation 生命周期和调用方同步后的 block 回收协议建立顺序。
2. **D2H read-after-write：** 写入 kernel 必须已经提交，源 block、buffer 和 ID 在完成前保持有效。执行可用的 D2H 前，worker 请求原始分配进程做 producer fence，而不是同步 worker 自己的 CUDA context。接收批次的 fence 只能用于 fence 开始前已收到的操作；更晚到达的操作重新 fence，合并请求采用最晚子操作到达时间。交换失败后后续传输进入失败状态，不能把迟到 ACK 当作新响应。保守的 owner 设备级同步会产生端到端成本。
3. **H2D 可见性先于通知：** 必须先完成传输和后端可见性边界，才能发布 layer-ready。D2H 则必须等待 READ 完成后才能报告 host 数据就绪。

native GDR 使用 SYNC_MEMOPS 和 CUDA 的 RDMA 写顺序/flush 支持。mapped GDR 对本 epoch 执行过 WRITE 的每个 QP 做一次小 read-back，等待完成，再调用兼容运行时的 `cudaDeviceSynchronize`，之后才发逐层通知。单独的 WRITE CQE 或 worker context 同步不能保证跨进程可见性。没有部署平台的跨进程硬件验证，不得去掉这些步骤。**服务中不要设置 `FLEXKV_GDR_SKIP_FLUSH`**；它会关闭一道可见性步骤，不能用于正确性验收。

`on_init_failure: original` 允许缺少 owner 元数据、endpoint/owner 注册失败时回退；`error` 使选中 GDR 的操作失败。严格硬件对比应使用 `error`，避免把 fallback 当成 GDR。实现**没有 staging fallback**。新的 host region 注册错误会令操作失败。开始 post 后，部分 post 失败、CQ 错误/超时、可见性失败均意味着完成状态不确定，因此终止 worker，防止复用可能仍在被访问的 buffer。普通 preflight 错误先排空已提交 chunk，再报告失败。

GDR 仅处理未压缩 GPU/CPU region-batch 传输。Mooncake CPU/REMOTE、SSD、GDS、NIXL 等存储路径保留独立 worker 和注册，不共享 GDR 的 PD/CQ/QP/MR；可共存不等于硬件资源容量有保证。原有限制仍有效：GDS 需要 SSD，NIXL 需要 GDS 且 effective TP=1，GDS 不能与 KV sharing 同用；host-only 构建不支持 GDS/nvcomp。REMOTE prefetch 必须先到 CPU 再做 H2D，writeback 必须先完成 D2H 再到 REMOTE。

## CPU 合同与硬件验证

保留的回归入口：

```bash
# 在仓库根目录执行，需要 Python 和 C++17 编译器。
python tests/gdr/test_contracts.py
# 需要 pytest；绕过面向硬件的父级 conftest。
python -m pytest -q --noconftest tests/test_rebase_gdr_config.py
```

`test_contracts.py` 使用必要的 fake CUDA/verbs 头文件编译 `tests/gdr/native_contract.cpp`，分别覆盖 native 和 mapped 变体。小型 CPU 合同检查默认 false 的 inline 执行、显式 dedicated 执行、同步 `run_batch` 完成/异常传播及 drain、H2D/D2H 往返、初始化 fallback/error 和 mapped 地址 alias。Python 配置/worker 合同使用 mocked native extension。直接执行脚本可避开面向硬件的 pytest 收集；通过 pytest 收集 C++ 合同需显式设置 `FLEXKV_RUN_GDR_TESTS=1`。

**这些是 fake CUDA/verbs 的 CPU 合同，不是 GPU/NIC 集成测试。** 它们不能证明物理 RDMA 可见性、真实 CUDA IPC 正确性、后端并发兼容性或性能。硬件 smoke、可见性实验和性能 launcher 不包含在这套最小测试中。以上命令仅说明使用方式，不表示验证已经通过。

部署前仍需单独验证真实 owner/worker 进程、两个传输方向、layer-ready 后立即读取的 consumer kernel、安全 block 复用、lease 释放和新一代 owner。单进程 payload 检查、额外同步之后最终读回正确，都不能证明跨进程可见性边界。

性能对比应固定模型/TP、layout、block 碎片度、cache/预热状态、线程上限、NIC 拓扑和背景负载，用 **ABABAB** 顺序多次交替测量（A 为基线，B 为 GDR）。报告延迟/吞吐分布和运行间波动，不以单次 warm serving req/s 下结论。一次差异不足以认定提升、回退或“处于噪声范围内”。正式计时关闭详细诊断；纯传输吞吐不能证明 serving 收益。

## 故障排查

- **初始化或注册失败：** 检查实际加载的扩展、peer-memory 支持、memlock、RDMA 库和驱动兼容性。NIC 端口 1 必须 active；以太网需要非零且类型明确的 RoCE v1/v2 GID。失败 QP 候选会销毁后重试，worker 必须使用 owner 最终选中的 endpoint。
- **拓扑不明确：** 自动选卡比较规范化 PCI 路径；路径缺失或最优候选并列时失败，不猜测编号。通过 INFO 级别的 `[GDR-NIC]` 检查，需要时显式设置 `gdr.nic_names`。
- **错误或陈旧数据：** 先检查 block 生命周期、owner producer 顺序和可见性步骤。不要通过允许 fallback、在可见性检查的 consumer 前增加同步、或关闭 flush 掩盖问题。
- **逐层超时：** 使用运行时支持的通知方式；mapped/host-only 环境不支持 `cudaLaunchHostFunc` 时优先使用 `polling`。检查 worker 错误和 eventfd 写失败；增加 `FLEXKV_LAYERWISE_WAIT_TIMEOUT_S`（默认 240 秒）不能修复丢失通知。
- **延迟异常：** 检查 CPU 线程过量和 owner 设备级 fence 成本。`OMP_NUM_THREADS`/`MKL_NUM_THREADS` 限制 CPU 库线程池，不控制 FlexKV 的 C++ 搬运线程。对比时固定这些设置，开启 dedicated GDR 线程前先测量。
