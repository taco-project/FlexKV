# FlexKV: 面向高性能分布式推理的KVCache Manager

**English Version**: [README.md](README.md)

FlexKV是腾讯云TACO团队和社区合作开发推出的面向超大规模 LLM 推理场景的分布式 KV Store 与多级缓存管理系统，利用多级缓存支撑推理引擎以获取更大吞吐及更低延迟。

FlexKV 采用 **Apache-2.0 开源协议**，详细信息请参见 [LICENSE](LICENSE) 文件。

## Updates

- **2026 年 8 月 19 日**：同步 public FlexKV `main` 的当前 SGLang connector，包含 DeepSeek V4 PR #31781 兼容和各 rank 对称的 store 所有权协议。详见 [flexkv/integration/sglang/README_zh.md](flexkv/integration/sglang/README_zh.md)。

- **2026 年 7–8 月**：传输性能与可运维性全面增强，包括 [GPU↔CPU 自适应多路径传输](https://github.com/taco-project/FlexKV/pull/203)、[可靠性与运行日志增强](https://github.com/taco-project/FlexKV/pull/233)、[优雅退出](https://github.com/taco-project/FlexKV/pull/238)、[分块注册 Host Memory](https://github.com/taco-project/FlexKV/pull/240)、[SSD 向量化 I/O](https://github.com/taco-project/FlexKV/pull/242) 和 [Op 级传输 Trace](https://github.com/taco-project/FlexKV/pull/247)。

- **2026 年 7 月 24 日**：支持将 [Mooncake Store](https://github.com/kvcache-ai/Mooncake) 作为基于 Key 的远端缓存层（[#231](https://github.com/taco-project/FlexKV/pull/231)），通过零拷贝 RDMA 实现集群级 KV 复用，并支持 DeepSeek-V4 的 SWA/state sidecar。

- **2026 年 7 月 21 日**：FlexKV 完成 DeepSeek-V4 适配（[#225](https://github.com/taco-project/FlexKV/pull/225)），支持异构 C4/C128/indexer KV group、FullKV + SWA 双缓存、attention/indexer compress-state sidecar 以及逐层恢复。详见 [SGLang 集成说明](flexkv/integration/sglang/README.md)和 [DeepSeek-V4 设计文档](docs/dsv4_compress_state_io_zh.md)。

- **2026 年 7 月 7 日**：🎉 FlexKV Connector 正式合入 [SGLang](https://github.com/sgl-project/sglang) 主干（[PR #29701](https://github.com/sgl-project/sglang/pull/29701)），可通过 `--enable-flexkv` 原生启用 CPU/SSD KV Cache Offloading。

- **2026 年 7 月 7 日**：新增 vLLM 在 Blackwell GPU 上的 NVFP4 KV Cache 字节级无损卸载与恢复支持（[#204](https://github.com/taco-project/FlexKV/pull/204)）。

- **2026 年 6 月 24 日**：新增 [逐层 KV 传输及 SGLang/Mooncake 集成](https://github.com/taco-project/FlexKV/commit/71dfa69)、[Pipeline Parallel 支持](https://github.com/taco-project/FlexKV/commit/1a91e7f)和 [HugePage Host Cache](docs/hugepage/README_zh.md)。

- **2026 年 3 月 17 日**：🎉 FlexKV 正式合并进入 [vLLM](https://github.com/vllm-project/vllm) 官方主干（[PR #34328](https://github.com/vllm-project/vllm/pull/34328)）！从 **vLLM v0.17.2** 起，`FlexKVConnectorV1` 已内置，**无需再手动打 patch**。详见 [docs/vllm_adapter/README_zh.md](docs/vllm_adapter/README_zh.md)。

- **2026 年 3 月 3 日**：🎉 FlexKV 正式合并进入 [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo)（[PR #5858](https://github.com/ai-dynamo/dynamo/pull/5858)）！FlexKV 成为 Dynamo 原生支持的 KV Cache Offloading 方案，实现 KV 感知路由与多级缓存卸载联合部署。详见 [docs/dynamo_integration/README_zh.md](docs/dynamo_integration/README_zh.md)。

- **2026 年 1 月 28 日**：集成 [Mooncake Transfer Engine](https://github.com/kvcache-ai/Mooncake)，FlexKV 支持基于 RDMA 的高性能跨节点 [分布式 KVCache 复用](docs/dist_reuse/README_zh.md)。

- **2026 年 1 月**：新增 TensorRT-LLM 支持（[#48](https://github.com/taco-project/FlexKV/pull/48)），vLLM 和 TRT-LLM 均支持 TP16（[#53](https://github.com/taco-project/FlexKV/pull/53)、[#59](https://github.com/taco-project/FlexKV/pull/59)）。

- **2025 年 12 月**：新增 GPU Direct Storage（GDS）支持（[#25](https://github.com/taco-project/FlexKV/pull/25)），实现 SSD 到 GPU 的直接传输，绕过 CPU。

- **2025 年 11 月**：FlexKV 从 client-server 模式升级为**可直接调用的库函数**（commit [0290841](https://github.com/taco-project/FlexKV/commit/0290841dce65ae9b036a23d733cf94e47e814934)），消除进程间通信开销，即 v1.0.0 API。

## 最新版本主要变更
### 功能
通用功能:
- 添加本地 get/put 的操作级回调 [#13](https://github.com/taco-project/FlexKV/pull/13)
- 添加分布式 KV Cache 共享支持，支持 CPU 和 SSD 之间的 KV Cache 共享，以及 PCFS 的分布式共享 ([#17](https://github.com/taco-project/FlexKV/pull/17))
- 添加 GDS (GPU Direct Storage) 支持 ([#25](https://github.com/taco-project/FlexKV/pull/25))
- TP16 支持 ([#26](https://github.com/taco-project/FlexKV/pull/26))
- 支持更多 kv cache 布局。现在包括：vLLM、SGLang、TensorRT-LM ([#27](https://github.com/taco-project/FlexKV/pull/27))
- GDS 重构和 gtensor 支持 ([#42](https://github.com/taco-project/FlexKV/pull/42))
- 支持直接从 CUDA IPC Handle 构造 TensorSharedHandle ([#44](https://github.com/taco-project/FlexKV/pull/44))


针对 vLLM:
- 在 vLLM 集成中支持 dp > 1 ([#18](https://github.com/taco-project/FlexKV/pull/18))
- 添加 vLLM 适配的启动脚本 ([#47](https://github.com/taco-project/FlexKV/pull/47))
- 支持 vLLM+FlexKV 的 TP16 ([#59](https://github.com/taco-project/FlexKV/pull/59))

针对 SGLang:
- SGLang `v0.5.16` 及以上版本已原生内置 FlexKV backend，无需再应用 patch（[sglang#29701](https://github.com/sgl-project/sglang/pull/29701)）
- 支持 DeepSeek-V4 异构 C4/C128/indexer KV group、FullKV + SWA 双缓存、compress-state sidecar 和逐层恢复（[#225](https://github.com/taco-project/FlexKV/pull/225)）。在配套的 SGLang 适配合入前，请使用 [sglang#31781](https://github.com/sgl-project/sglang/pull/31781) 并固定到 [`ee0465a`](https://github.com/sgl-project/sglang/commit/ee0465a09196421a6e4d53a3103eccdef1dd32ac)。详见 [SGLang 集成说明](flexkv/integration/sglang/README_zh.md)

针对 TensorRT-LLM
- 在 TensorRT-LLM 上支持使用 FlexKV ([#48](https://github.com/taco-project/FlexKV/pull/48))
- 支持 TensorRT-LLM+FlexKV 的 TP16 ([#53](https://github.com/taco-project/FlexKV/pull/53))
### 优化
- MLA d2h 传输优化 ([#19](https://github.com/taco-project/FlexKV/pull/19))
- 优化 SSD I/O ([#33](https://github.com/taco-project/FlexKV/pull/33))
- 增强缓存淘汰机制，引入频率感知的宽限时间 ([#38](https://github.com/taco-project/FlexKV/pull/38))
- 在 RadixTree 中使用 std::unordered_map 替代 std::map ([#41](https://github.com/taco-project/FlexKV/pull/41))

更多详细信息，请参阅 [CHANGELOG](CHANGELOG.md)

## 如何使用

### 安装依赖

```bash
apt install liburing-dev
apt install libxxhash-dev
apt install libhiredis-dev
```

### 编译 FlexKV

```bash
./build.sh
# ./build.sh --release for cython package
```

### ROCm 双路径构建

支持的纯 L2、逐层分片布局可显式开启[逐层 HSA 搬运后端](docs/rocm_layerwise_hsa.md)。
默认关闭；启用条件、回退、资源生命周期和验证边界见该说明。

请使用已安装 ROCm PyTorch 且 `hipcc` 在 `PATH` 中的环境，然后执行：

```bash
./build.sh --rocm
```

ROCm 目标的 H2D、D2H 默认均使用经典 CTA kernel 传输。设置 `FLEXKV_USE_CE_TRANSFER_H2D=1` 或 `FLEXKV_USE_CE_TRANSFER_D2H=1` 可将对应方向切换为 CE（SDMA）；显式 `0` 选择 kernel。不构建 GDS/cuFile、nvCOMP 压缩或 NVTX tracing。

ROCm 默认将显式注册的 CPU 池按约 1 GiB 分段，限制主存页面迁移引起的 USERPTR 映射重建代价；CUDA 默认仍为整池注册。`FLEXKV_CUDAHOST_CHUNK_SIZE_GB` 可覆盖该值，显式设为 `0` 恢复整池注册。分段保持 CPU block 与系统页对齐，并使用各段的 device VA 地址表；传输完成同步保持不变。详见[根因与复现方法](docs/rocm_userptr_revalidation.md)。

FlexKV 启动时会尽力检测宿主机的 AMDGPU 内核驱动版本。版本小于等于
`6.14.14` 时会输出 `ERROR`，说明长压环境中已观察到的风险：Layerwise
H2D/CE 传输长时间卡顿、健康检查失败及 watchdog 触发服务退出。该检查仅告警，
不会阻止服务启动；生产使用前应将 AMD 驱动/固件栈升级至阈值以上，并完成长压
回归。

### 在 vLLM 中使用 FlexKV

见[docs/vllm_adapter/README_zh.md](docs/vllm_adapter/README_zh.md)

### 在 TensorRT-LLM 中使用 Flexkv

见[docs/trtllm_adaption/README_zh.md](docs/trtllm_adaption/README_zh.md)

### 在 SGLang 中使用 FlexKV

见 [flexkv/integration/sglang/README_zh.md](flexkv/integration/sglang/README_zh.md)

### FlexKV和Dynamo框架的集成

见[docs/dynamo_integration/README_zh.md](docs/dynamo_integration/README_zh.md)

## 设计框架

<div align="center">
  <img src="docs/images/flexkv_architecture.png" alt="FlexKV Architecture" width="70%" />
</div>

FlexKV 整体由三个核心模块构成：  
- **StorageEngine**  
- **GlobalCacheEngine**  
- **TransferEngine**

### StorageEngine

StorageEngine 根据配置初始化三级缓存，将请求中的多个 token 组合成一个 block，并以 block 为单位存储 KVCache，保持与 GPU 内部完全一致的 KV 形状（shape）。通过 block ID 计算实际存储偏移量。

此外，用户可启用 *block-wise 模式*，将多个网络层（layer）及 KV 的缓存合并为更大的 block，通过增大 I/O 单位提升传输效率。

### GlobalCacheEngine

GlobalCacheEngine 作为 FlexKV 的控制面，负责决策数据传输的方向，以及源端与目标端的 block ID。

缓存维护：
- 一个 **RadixTree**，用于前缀匹配（match/insert）
- 一个 **内存池（mempool）**，用于追踪空间使用并触发淘汰机制

当新请求到达时，GlobalCacheEngine 会比较三级存储介质中已匹配的 token 数量，并决策是否从 SSD 或 扩展存储 拉取对应 block，经由 内存 中转至 GPU。

### TransferEngine

TransferEngine 作为 FlexKV 的数据面，负责执行 GlobalCacheEngine 的传输决策。

核心特性包括：
- 多进程架构：每个进程通过多线程实现并行传输
- 支持io_uring等高性能 I/O 技术，进一步加速数据传输

### FlexKV 三级缓存

FlexKV 利用成本更低的存储介质，缓解因 GPU 显存不足而导致 KVCache 被丢弃并重新计算的问题。

三级缓存结构如下：
- **CPU 内存** —— 第一级外部缓存
- **本地 SSD** —— 第二级持久化缓存
- **扩展存储（如云存储等）** —— 第三级分布式缓存，支持更大容量与跨节点共享

FlexKV 在处理 *get* 请求时：
- 检索三级缓存，提升命中效率
- 当空间不足时，执行逻辑层面的 LRU 淘汰，无需触发实际数据传输。

#### 异步调用设计：
- *get*请求可以异步调用，*get*匹配和传输时间可以通过预取与之前的计算重合。
- *put*请求可以异步调用，从GPU copy到内存的时间可以与之后的计算重合。内存与SSD以及扩展存储间的传输则完全由TransferEngine之后执行，主进程不感知。

### 分布式 KVCache 复用

FlexKV 支持分布式 KVCache 复用，实现多节点间的高效共享。

核心特性包括：
- **分布式 RadixTree**：每个节点维护全局索引的本地快照，避免查询时的中心化瓶颈和网络往返。
- **租约机制**：保证跨节点数据传输期间的数据有效性。
- **Upload & Rebuild**：本地索引定期上传到全局元数据存储 (GMS，通常是 Redis 服务)，并通过拉取其他节点的元数据重建分布式索引。
- **Mooncake Transfer Engine**：我们使用 [Mooncake Transfer Engine](https://github.com/kvcache-ai/Mooncake) 这一基于 RDMA 的传输引擎，实现节点间高性能 KVCache 传输。

## Prometheus 监控

FlexKV 原生集成了基于 Prometheus 的运行时监控框架，覆盖 Python 和 C++ 两层关键路径。采用**零侵入**设计——只需设置环境变量 `FLEXKV_ENABLE_METRICS=1`，即可自动收集缓存命中/未命中、内存池状态、数据传输等核心指标，并通过标准 HTTP 端点暴露给 Prometheus 采集和 Grafana 可视化。

完整的指标列表、环境变量配置、监控栈（Prometheus + Grafana）部署指南，请参阅 [docs/monitoring/README_zh.md](docs/monitoring/README_zh.md)。

## 持续集成

Pull Request 和受保护分支 push 会在 GitHub Actions 中构建 release wheel，并运行 CPU
单元测试。Runner 配置、测试范围、参考耗时、本地复现步骤和产物上传规则详见
[CI 文档](docs/ci/README_zh.md)。

## 分支策略

本项目的分支管理策略如下：

- **`main` 分支**：主开发分支，包含最新的功能和变更。所有拉取请求都直接合并到 `main` 分支，以确保快速迭代和持续集成。

- **`release-*` 分支**：当 `main` 分支达到稳定状态时，我们会创建专门的发布分支（例如 `release-1.0`、`release-1.1`），为用户提供稳定、可用于生产环境的版本。

注意：在已发布版本中发现的关键修复会直接应用到对应的 `release-*` 分支，然后回退到 `main` 分支，以保持所有活跃分支的一致性。

## Roadmap

- **缓存引擎共进程化**：dev 分支将进一步优化 Cache Engine 的实现、集成和调用，并同步更新相关 API 支持
- **加速框架支持**：深化 vLLM、SGLang 和 TensorRT-LLM 原生集成，并扩展更多推理引擎支持
- **分布式查询支持**：实现可扩展的分布式 KVCache 查询能力
- **延迟优化**：通过预取、压缩等手段进一步降低 *get* 请求延迟
