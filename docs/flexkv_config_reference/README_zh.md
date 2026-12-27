# FlexKV 配置使用指南

本指南详细说明如何配置和使用 FlexKV 的在线服务配置文件（`flexkv_config.json`），涵盖所有参数的含义、推荐值及典型使用场景。

---

## 基础配置选项

### 一、通过文件配置

如果设置了环境变量 `FLEXKV_CONFIG_PATH`，将优先使用该变量指定的配置文件。支持yml和json两种文件类型。

以下是一个同时开启 CPU 和 SSD 缓存层的推荐配置示例：

yml配置：
```yml
cpu_cache_gb: 32
ssd_cache_gb: 1024
ssd_cache_dir: /data/flexkv_ssd/
enable_gds: false
```
或使用json配置：
```json
{
  "cpu_cache_gb": 32,
  "ssd_cache_gb": 1024,
  "ssd_cache_dir": "/data/flexkv_ssd/",
  "enable_gds": false
}
```
- `cpu_cache_gb`：CPU 缓存层容量，单位为 GB，不能超过物理内存。
- `ssd_cache_gb`：SSD 缓存层容量，单位为 GB。建议大于 `cpu_cache_gb`并为`FLEXKV_MAX_FILE_SIZE_GB`的整数倍，若仅用CPU缓存则设为 0（此时不启用 SSD 缓存）。
- `ssd_cache_dir`：SSD 缓存数据的存放目录。若有多块 SSD，可通过分号 `;` 分隔多个挂载路径。例如 `ssd_cache_dir: /data0/flexkv_ssd/;/data1/flexkv_ssd/`，以提升带宽。
- `enable_gds`：是否启用 GPU Direct Storage（GDS）。如硬件和驱动支持，开启后可提升 SSD 到 GPU 的数据吞吐能力。默认关闭。
- `swa_multi_group`：DeepSeek-V4 SWA sidecar 开关。未配置或设为 `true` 时，SWA KV 会与 attention/indexer compress state 一起存取；显式设为 `false` 时保留 SWA KV 存取，但不注册或存取 state。

如需切换到 SWA-only，可在配置文件中显式添加：

```yml
swa_multi_group: false
```

---

### 二、通过环境变量配置

未设置 `FLEXKV_CONFIG_PATH` 时，集成代码从环境变量加载下列 UserConfig 字段。

> 使用配置文件时，UserConfig 字段从文件加载，不与其对应环境变量合并。部分运行时设置（例如 `FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES` 和 `FLEXKV_CUDAHOST_CHUNK_SIZE_GB`）直接读取环境变量，仍然生效；请参阅各配置项说明。

| 环境变量             | 类型  | 默认值        | 说明                                                                                                            |
|----------------------|-------|-------------|----------------------------------------------------------------------------------------------------------------|
| `FLEXKV_CPU_CACHE_GB`    | int   | 16          | CPU 缓存层容量，单位为 GB，不能超过物理内存
| `FLEXKV_SSD_CACHE_GB`    | int   | 0           | SSD 缓存层容量，单位为 GB。建议设置大于 `FLEXKV_CPU_CACHE_GB`并为`FLEXKV_MAX_FILE_SIZE_GB`的整数倍，若仅用CPU缓存则设为 0（此时不启用 SSD 缓存）               |
| `FLEXKV_SSD_CACHE_DIR`   | str   | "./flexkv_ssd" | SSD 缓存数据的存放目录。若有多块 SSD，可通过分号 `;` 分隔多个挂载路径。例如 `"/data0/flexkv_ssd/;/data1/flexkv_ssd/"`，以提升带宽                  |
| `FLEXKV_ENABLE_GDS`      | bool  | 0           | 是否启用 GPU Direct Storage（GDS）。如硬件和驱动支持，开启后可提升 SSD 到 GPU 的数据吞吐能力。默认关闭，开启请设为 1                    |
| `FLEXKV_USE_HUGEPAGE_CPU_BUFFER` | bool | 0 | 是否为通用 CPU KV cache 启用 HugePage。默认关闭，开启请设为 1 |
| `FLEXKV_USE_HUGEPAGE_TMP_BUFFER` | bool | 0 | 是否为 `enable_p2p_ssd` 场景下的 tmp CPU staging buffer 启用 HugePage。默认关闭，开启请设为 1 |
| `FLEXKV_HUGEPAGE_SIZE_BYTES` | int | 2097152 | HugePage 大小，默认 2 MiB。如果宿主机准备的是 1 GiB HugePage，可设为 `1073741824` |
| `FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES` | int | HugePage 大小 | 将可共享 HugePage backing mapping 补齐到该边界，同时保持 tensor 的 logical length 不变。使用会把 external buffer 等分的 Mooncake 版本时，可设为 `33554432`（32 MiB）以保证子段仍按 HugePage 对齐 |
| `FLEXKV_MOONCAKE_MAX_MR_SIZE_BYTES` | int | 549755813888 | 单个 Mooncake external MR 的最大字节数，也可在 YAML/JSON 中使用 `mooncake_max_mr_size_bytes`；传输层限制为 2 GiB 时设为 `2147483648` |
| `FLEXKV_MOONCAKE_MR_SPLIT_POLICY` | str | `strict` | Mooncake external MR 切分策略：`strict` 同时保持 KV block、指针和大小对齐；`block_boundary` 保证每个 KV block 完整位于单个 MR，同时允许派生 MR 的指针/大小不对齐。2 GiB 等小 MR 上限可在 YAML/JSON 中设置 `mooncake_mr_split_policy: block_boundary` |
| `FLEXKV_CUDAHOST_CHUNK_SIZE_GB` | float | 0 | HugePage host buffer 执行 `cudaHostRegister` 时的分段大小，单位为 GB。默认 `0` 表示整块一次性注册；设为大于 0 时按该大小分段注册（并对应分段反注册），可避免超大 buffer 一次注册失败。分段大小会自动向下对齐到 4 KiB 页边界，并预留少量对齐余量 |
| `FLEXKV_SWA_MULTI_GROUP` | bool | 未设置（自动开启） | DeepSeek-V4 下未设置或设为 `1` 时，SWA KV 与 attention/indexer compress state 一起存取；设为 `0` 时只保留 SWA KV 存取 |

---

## 高级配置选项
高级配置主要针对需要精细化性能优化或自定义特殊需求的用户，建议对 FlexKV 具备一定理解的用户使用。
支持覆盖的全局配置字段可通过 YAML/JSON 文件设置；同一字段同时设置时，文件覆盖环境变量生成的值。部分配置直接从环境变量读取，不支持文件覆盖；未设置时使用内置默认值。
如果在配置文件中设置，请去除`FLEXKV_`前缀并全部转换为小写，例如在yml文件中设置`server_client_mode: 1`将会覆盖`FLEXKV_SERVER_CLIENT_MODE`环境变量的值。
部分配置只能通过环境变量设置。

### 启用/禁用FLEXKV

> 注：该配置只能通过环境变量设置

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `ENABLE_FLEXKV` | bool | 1 | 0-禁用FLEXKV，1-启用FLEXKV |

---

### 多实例模式配置

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_SERVER_CLIENT_MODE` | bool | 0 | `server_client_mode`: 是否强制启用服务器-客户端模式 |
| `FLEXKV_SERVER_LAUNCH_MODE` | str | "embedded" | 共享 Server 的所有权：`embedded` 由 client 0 启动；`external` 下所有实例仅作为 client |
| `FLEXKV_SERVER_RECV_PORT` | str | "ipc:///tmp/flexkv_server" | `server_recv_port`: 服务器接收端口配置，多实例模式下不同实例应当使用相同的端口 |
| `FLEXKV_INSTANCE_NUM` | int | 1 | 推理引擎实例的数量 |
| `FLEXKV_INSTANCE_ID` | int | 0 | 推理引擎实例ID |

---

### KV 缓存布局类型

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_CPU_LAYOUT` | str | BLOCKFIRST | CPU 存储布局，可选`LAYERFIRST`和`BLOCKFIRST`, 推荐使用`BLOCKFIRST` |
| `FLEXKV_SSD_LAYOUT` | str | BLOCKFIRST | SSD 存储布局，可选`LAYERFIRST`和`BLOCKFIRST`, 推荐使用`BLOCKFIRST` |
| `FLEXKV_REMOTE_LAYOUT` | str | BLOCKFIRST | REMOTE 存储布局，可选`LAYERFIRST`和`BLOCKFIRST`, 推荐使用`BLOCKFIRST` |
| `FLEXKV_GDS_LAYOUT` | str | BLOCKFIRST | GDS 存储布局，可选`LAYERFIRST`和`BLOCKFIRST`, 推荐使用`BLOCKFIRST` |

---

### CPU-GPU 传输优化

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_USE_CE_TRANSFER_H2D` | bool | 0 | 是否使用 cudaMemcpyAsync 实现 Host→Device 传输，可以避免占用 SM，但是传输速度会降低 |
| `FLEXKV_USE_CE_TRANSFER_D2H` | bool | 0 |  是否使用 cudaMemcpyAsync 实现 Device→Host 传输，可以避免占用 SM，但是传输速度会降低 |
| `FLEXKV_TRANSFER_NUM_CTA_H2D` | int | 4 | H2D 传输使用的 CUDA thread block (CTA) 数量，仅在`FLEXKV_USE_CE_TRANSFER_H2D`为0时生效 |
| `FLEXKV_TRANSFER_NUM_CTA_D2H` | int | 4 | D2H 传输使用的 CUDA thread block (CTA) 数量，仅在`FLEXKV_USE_CE_TRANSFER_D2H`为0时生效 |
| `FLEXKV_CE_PATH_OPT` | bool | 1 | 是否启用 CE 优化路径（五路自适应策略）。`0` = baseline（`PER_BLOCK` 逐块 memcpy，无优化）；`1` = 优化路径（`CONTIG_DIRECT` / `SEGMENT_DIRECT` / `SEGMENT_SCATTER` / `GATHER_SCATTER` / `GATHER_DIRECT` 自动选择，**默认**）。仅在 `FLEXKV_USE_CE_TRANSFER_H2D` 或 `FLEXKV_USE_CE_TRANSFER_D2H` 为 1 时生效 |
| `FLEXKV_CE_SEGMENT_THRESHOLD` | int | 8 | `SEGMENT_DIRECT` 与 `GATHER_SCATTER` 的段数切换阈值（仅 `FLEXKV_CE_PATH_OPT=1` 时生效）。**对 LAYERFIRST 场景生效**（非连续段数 ≤ 阈值时走 `SEGMENT_DIRECT`，否则走 `GATHER_SCATTER`）。BLOCKFIRST 场景走 `GATHER_DIRECT`，其内部分别在「整块直传」与「逐块拷贝」两种实现间切换（取决于是否一次性传输整层），其中逐块实现可启用 `cudaMemcpy2DAsync` 快路径（受 `FLEXKV_ENABLE_CE_MEMCPY2D` 控制）；`segment_threshold` 还用于 `SEGMENT_SCATTER` / `GATHER_SCATTER` 的 `cudaMemcpy2DAsync` 分支选择 |
| `FLEXKV_KV_SHARED_ACROSS_RANKS_MODE` | str | "sharded" | **仅适用于 MLA 场景**（kv_heads=1，所有 TP rank 的 KV 相同）。控制 D2H 时 CPU KV Cache 的写入模式。可选值：<br/>• `rank_rotate` - 跨请求轮换 designated rank 写完整 KV，避免单 rank 持续满载导致热节流，配合 CE 效果最佳<br/>• `sharded` - **默认**。每个 GPU 写 1/N 分片拼成一个完整 KV（需要 `chunk_size % num_gpus == 0`）<br/>• `all_write` - 每个 GPU 写完整 KV 到各自位置（CPU 内存占用 N×）<br/>• `rank0_only` - 仅 rank 0 写完整 KV<br/>• `layer_parallel` - 按 layer 并行写入 |
| `FLEXKV_ENABLE_CE_MEMCPY2D` | bool | 1 | 控制 `SEGMENT_SCATTER` / `GATHER_SCATTER` / `GATHER_DIRECT` 中的 `cudaMemcpy2DAsync` strided 快路径（D2H 与 H2D 双向生效）。`1` = **默认**：使用 `cudaMemcpy2DAsync` 做 strided GPU↔CPU 直传，在 NVIDIA 上快，但在其他平台上慢或不受支持；`0` = 可移植的 staging buffer + CPU scatter/gather 路径，用于这些平台。仅在 CE 传输开启且选择上述三条路径之一时生效；`CONTIG_DIRECT` / `SEGMENT_DIRECT` 不受影响 |
| `FLEXKV_CE_GATHER_THREADS` | int | 4 | CPU 并行 gather/scatter 线程池的线程数，用于 `SEGMENT_SCATTER` / `GATHER_SCATTER` 路径（BLOCKFIRST 散列布局）。未设置 = `4`（开启并行，默认 4 线程）；`0` = 关闭并行（单线程 memcpy 基线）；`N>0` = 开启并行，使用 N 个线程（含调用线程）。线程池为 `thread_local`——每个 GPU 调度线程拥有独立的线程池，无跨 GPU 竞争。LAYERFIRST 布局会将连续 block 合并为一次大拷贝，不使用线程池 |
| `FLEXKV_CE_GATHER_NT` | bool | 1 | 控制 CPU scatter/gather 路径中对 staging buffer / KV pool 目标地址的非时间（NT）存储（AVX-512 / AVX2 streaming store）。`1` = **默认**：使用 NT 存储以避免 RFO 流量和缓存污染；`0` = 回退到 `std::memcpy`。非 x86 平台不支持 NT 存储，无论此设置如何均使用 `memcpy` |
| `FLEXKV_LAYERWISE_NOTIFY_MODE` | str | "hostfunc" | layerwise H2D 传输在每个 layer batch 完成后通知推理引擎的机制：<br/>• `hostfunc` - 默认。使用 `cudaLaunchHostFunc` 在 CUDA stream 上排队一个 host callback，GPU 完成该 batch 时精确触发<br/>• `polling` - 后台线程通过 `cudaEventQuery` 轮询每 batch 的 CUDA event，所有 GPU 完成该 batch 后立即写 eventfd。避免 `cudaLaunchHostFunc` 的跨线程调度开销；在 NVIDIA 8x GPU 上实测快于 `hostfunc`（cuda 引擎：small 0.60→0.40ms 1.50x，medium 4.39→1.87ms 2.35x，large 16.79→16.62ms 1.01x）。代价是每个 `LayerwiseTransferGroup` 实例占用一个 busy-polling CPU 线程 |

---

### CUDA MPS（Multi-Process Service）

FlexKV 不会自动启动或停止 CUDA MPS（`FLEXKV_ENABLE_MPS` 已移除），请在**启动推理引擎之前**手动启动 MPS daemon。在 daemon 启动前就已初始化 CUDA 的进程不会接入 MPS。

FlexKV 的传输 worker 是独立进程，默认的 H2D/D2H 拷贝是 SM 上的 kernel。不开 MPS 时，GPU 会让它们与推理引擎的 kernel 分时执行，传输（包括 layerwise H2D）无法与计算重叠。

```bash
nvidia-cuda-mps-control -d            # 启动 MPS daemon
# 启动推理引擎
echo quit | nvidia-cuda-mps-control   # 推理引擎退出后停止 daemon
```

---

### CPU KV 池 NUMA 分布

> 注：该配置只能通过环境变量设置

FlexKV 的 KVServer 由 `dp_client_id == 0` 的调用方拉起（例如 SGLang 中 GPU0 的 scheduler），所有 GPU 共用的 CPU KV 池在它派生的 TransferManager 进程中分配。Linux 的内存策略（mempolicy）和 CPU 亲和性会随 fork/exec 继承；当推理引擎把每个 rank 绑到所在 GPU 的 NUMA 节点时（如 SGLang 默认的 `SGLANG_AUTO_NUMA_BIND=1`，即 `numactl --cpunodebind=N --membind=N`），整个 CPU KV 池都会落到 GPU0 所在节点，经 Mooncake 的 RDMA 传输也只走该节点的网卡。

开启后（默认关闭，需设置 `FLEXKV_ENABLE_CPU_CACHE_NUMA_SPREAD=1`）FlexKV 参照 Mooncake 的 `allocate_buffer_numa_segments`：

1. KVServer / TransferManager 启动时丢弃继承的绑定：CPU 亲和性重置为所有参与节点的 CPU，进程内存策略改为在这些节点间 interleave。
2. CPU KV 池（含 SWA 池）按节点数切成连续的若干段，每段对应一个节点，并用 `mbind(MPOL_PREFERRED)` 设到该节点。段边界同时对齐 KV block 和页（HugePage 时还对齐 `FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES`），不会有 block 跨段。
   - 默认内存：池子是一个 memfd（shmem）。先 `mbind` 设好段策略，再在 TransferManager 中每段用该节点的 CPU 并行 `fallocate` 预分配，日志中会打印 `populated in Xs`。如果不预分配，就要等 16 个 worker 的 `cudaHostRegister` 和 Mooncake 的 `ibv_reg_mr` 并发触发缺页，实测注册会慢约 3 倍。同时也省掉了旧路径里 torch 把私有 tensor 拷进 `/dev/shm` 的那一次全量拷贝。
   - HugePage（`FLEXKV_USE_HUGEPAGE_CPU_BUFFER=1`）：hugetlb 的 mbind 只对当前 VMA 生效，因此会在 TransferManager 中先用各节点本地的线程预分配全部大页（与 Mooncake 相同）。若某节点空闲大页不足会打印告警，超出部分溢出到其他节点。
3. Mooncake Store 后端按段分别注册 MR（每段内部仍遵循 `FLEXKV_MOONCAKE_MAX_MR_SIZE_BYTES` / `FLEXKV_MOONCAKE_MR_SPLIT_POLICY`）。Mooncake 依据每个 MR 首页所在节点把它标记为 `cpu:N`，因此每一段的 RDMA 读写都会选用该节点的本地网卡。

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_ENABLE_CPU_CACHE_NUMA_SPREAD` | int | 0 | 只接受 `0` / `1`，其他值启动时报错。`1`：开启上述 NUMA 分布（重置继承的绑定、CPU 池按节点分段、Mooncake MR 按段注册）。`0`：保持旧行为，内存跟随启动进程的绑定 |
| `FLEXKV_NUMA_NODES` | str | 未设置 | 参与分布的节点列表，例如 `0,1` 或 `0-3`，会与进程的 `Mems_allowed` 取交集。未设置时使用 `Mems_allowed` 中所有带 CPU 的节点（不含仅有内存的 CXL/HBM 节点）。可用节点少于 2 个时不做任何处理 |

Linux 下可用 `FLEXKV_CPUS` 指定 CPU 列表，例如 `8-11,24-27`。也可用 `FLEXKV_CPUS_PER_NODE` 在每个可用 NUMA 节点选择末尾指定数量的物理核及其 SMT 线程。显式 CPU 列表优先。配置在重置 NUMA 绑定后应用于独立的 KVServer 和 TransferManager，进程内运行时沿用宿主进程的放置。默认均未设置。

说明：

- 以下情况会打印告警并退回为不分段：容器禁止 `mbind` / `set_mempolicy`（Docker 需 `--cap-add SYS_NICE`），或 `lcm(block 大小, 页/映射对齐)` 太大、无法均匀切分。注意退回后**不等同于** `0`：KVServer / TransferManager 继承的绑定此时已被重置（CPU 亲和性扩展到所有参与节点；`set_mempolicy` 成功时内存策略为 interleave），CPU 池按重置后的策略分配，而不是跟随启动进程的绑定。需要完全的旧行为请设为 `0`。
- 日志关键字：`[NUMA][TransferManager] ... reset inherited binding`、`[NUMA] CPU pool ... spread over nodes`，以及 `[MooncakeStoreBackend] registering external MRs: ... regions=[(ptr, size, 'cpu:0'), (ptr, size, 'cpu:1')]`。运行时可用 `numastat -p <TransferManager pid>` 或 `numastat -m` 确认各节点的 Shmem/HugePages 占用。
- 由于 CPU 池被所有 GPU 共享，同一个 block 可能被任意 GPU 读写，H2D/D2H 仍会有约一半流量跨 NUMA；本功能保证的是内存容量和 RDMA 网卡负载在节点间均衡。

---

### SSD I/O优化

> 注：`iouring_entries`设置为0即禁用iouring，不推荐设置为0。

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_MAX_FILE_SIZE_GB` | float | -1 | 单个 SSD 文件的最大大小，-1表示不限 |
| `FLEXKV_IOURING_ENTRIES` | int | 512 | io_uring 队列深度，推荐设为 `512` 以提升并发 IO 性能 |
| `FLEXKV_HOST_BLOCK_ALIGN` | int | 1 | 多 layer group 的 CPU/SSD 块补齐到该字节数的整数倍。开 SSD 层时建议设 `4096`，SSD 读写才能走 O_DIRECT（DeepSeek V4.1 的块不是 4 KiB 的整数倍） |
| `FLEXKV_IOURING_FLAGS` | int | 0 | io_uring 标志位，默认为 0|
| `FLEXKV_IOURING_MAX_RINGS` | int | 0 | 每个 SSDIOCTX 的 io_uring 分片环上限；`0` 表示按 CPU 核数自动取 `min(16, 核数)`。懒扩容时若新环 `io_uring_queue_init` 失败，该环会被丢弃（不占池容量、不影响并发），失败次数见 `get_io_stats()["grow_failures"]` |
| `FLEXKV_IOURING_STUCK_POLICY` | string | wait | 排空时已提交取消、但在途请求仍不返回（或等待本身返回不可恢复错误）时的策略。`wait`（默认）每 10 秒告警并继续等待，绝不带着在途请求返回（内核仍持有用户缓冲区，提前返回会造成 use-after-free）；`abort` 记录诊断后 `std::abort()`，用于要求进程有界退出而非挂起的部署 |
| `FLEXKV_IOURING_STUCK_MS` | int | 30000 | 取消请求后判定“卡死”的等待毫秒数，仅在 `FLEXKV_IOURING_STUCK_POLICY` 生效时使用 |
| `FLEXKV_SSD_IO_OPT` | bool | 1 | SSD↔CPU 传输的 I/O 优化总开关（默认开启）。开启后系统会自动把多次零散的小 I/O 合并成更少的大 I/O，减少系统调用开销、提升传输效率；设为 `0` 则退回最基础的一对一传输（功能正确但更慢） |


---

### 多节点TP

> 注：这些配置只能通过环境变量设置

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_MASTER_HOST` | str | "localhost" | 多节点TP的主节点IP |
| `FLEXKV_MASTER_PORTS` | str | "5556,5557,5558" | 多节点TP的主节点端口。使用三个端口，用逗号分隔 |

---

### 日志配置

> 注：这些配置只能通过环境变量设置

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_LOGGING_PREFIX` | str | "FLEXKV" | 日志前缀 |
| `FLEXKV_LOG_LEVEL` | str | "INFO" | 日志输出等级，可选："DEBUG"  "INFO" "WARNING"  "ERROR"  "CRITICAL" "OFF" |
| `FLEXKV_NUM_LOG_INTERVAL_REQUESTS` | int | 200 | 日志输出间隔请求数 |

---

### 追踪和调试

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_ENABLE_TRACE` | bool | 0 | 是否启用性能追踪。生产环境建议关闭（`0`）以减少开销 |
| `FLEXKV_TRACE_FILE_PATH` | str | "./flexkv_trace.log" | 追踪日志路径 |
| `FLEXKV_TRACE_MAX_FILE_SIZE_MB` | int | 100 | 单个追踪文件最大大小（MB） |
| `FLEXKV_TRACE_MAX_FILES` | int | 5 | 最多保留的追踪文件数 |
| `FLEXKV_TRACE_FLUSH_INTERVAL_MS` | int | 1000 | 追踪日志刷新间隔（毫秒） |


---

### 控制面优化

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_INDEX_ACCEL` | bool | 1 | 0-启用Python版本RadixTree实现，1-启用C++版本RadixTree实现 |
| `FLEXKV_EVICTION_POLICY` | str | "lru" | 缓存淘汰策略，可选 "lru"、"lfu"、"slru"、"fifo"、"mru" 和 "filo"。 "lru" 表示最近最少使用，"lfu" 表示最不经常使用，"fifo" 表示先进先出，"mru" 表示最近最多使用，"filo" 表示先进后出 |
| `FLEXKV_EVICT_RATIO` | float | 0 | cpu，ssd一次evict主动淘汰比例（0.0 = 不设置最小批量比例；仍需满足请求和利用率阈值）。例如设置 `0.05` 时，每轮请求的最小批量为总块数的 5%，实际结果取决于策略和可驱逐块 |
| `FLEXKV_EVICT_START_THRESHOLD` | float | 1.0 | 触发主动淘汰的内存利用率阈值。当缓存利用率达到该比例时，FlexKV 开始主动淘汰节点。例如 `0.7` 表示缓存占用达到 70% 时即开始淘汰。设为 `1.0` 时，空闲块不足仍可能在缓存未满时触发淘汰 |
| `FLEXKV_HIT_REWARD_SECONDS` | int | 0 | 每次缓存命中时向节点的有效访问时间叠加的额外秒数，为 LRU 增加频率感知能力。设为 `0`（默认值）时为标准 LRU 行为。设为正数时，频繁命中的节点会累积额外的保护时间，使其更难被驱逐。详见[驱逐策略指南](../eviction_policy/README_zh.md) |

---

### 分段预取

分段预取默认关闭。策略、限额、配置示例和兼容性要求见
[SGLang 集成指南](../../flexkv/integration/sglang/README_zh.md#分段远端预取)。
Mooncake Store 和控制消息的性能选项见[缓存层性能控制](../cache_tier_performance_controls_zh.md)。

---

### SGLang 集成

> 注：以下配置仅在使用 SGLang 集成（`flexkv.integration.sglang.connector`）时生效。

| 环境变量 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `FLEXKV_ENABLE_COLLECTIVE_SYNC` | bool | 1 | 是否启用跨 rank 集合同步（scatter/barrier/all_reduce）。该同步主要用于 Pipeline Parallelism (PP) 场景下各 stage 间的协调。在不使用 PP 的部署中可设为 0 关闭以减少同步开销、提升性能 |

## Worker 启动超时

- `FLEXKV_WORKER_SPAWN_TIMEOUT_S`（默认 `60` 秒）：限制 TransferManager 子进程启动握手的等待时间。
- `FLEXKV_READY_TIMEOUT_S`（默认 `360` 秒）：限制 SGLang connector 注册后等待 FlexKV 就绪的时间。

两者必须为有限的正数，不影响传输排空和关闭超时。初始化失败时，父进程错误包含子进程 traceback；就绪后仍会检查 worker 健康状态。
