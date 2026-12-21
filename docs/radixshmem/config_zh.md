# radixshmem 模式配置

[English](config_en.md)

FlexKV 以 radixshmem 作为 CPU 层（索引 + SlotStore + 跨节点拉取）。配置分两处：

| 谁 | 载体 | 内容 |
|---|---|---|
| 运维 | `radix-server` 命令行，每节点一个进程 | 名字、SlotStore 字节预算与 SWA 占比、hugepage、传输引擎、集群成员（etcd、网卡、rank）、索引调优 |
| FlexKV | 环境变量（第 1 节） | 是否启用、attach 哪个 server、CPU 布局、多实例 |

FlexKV 只实例化 `radixshmem.RadixClient`：第一个 client 把几何（每 block 的 token 数、一个 CPU block 和一个 SWA page
的字节数、SWA 窗口、slot 对齐）交给 server，server 按 `--data-bytes` 和 `--swa-ratio` 规划各池的 slot 数并发布，
每个 FlexKV 进程 attach 时把 slot 数采纳到 `CacheConfig`（`num_cpu_blocks`、`swa.num_slots`）。CPU 层容量由
`radix-server --data-bytes` 决定，`cpu_cache_gb` 在该模式下不起作用（KVManager 启动时打印一条提示：部署显式设置了
`cpu_cache_gb` 时是 WARNING，否则是 INFO）。

实现：`flexkv/server/shm_radix_bootstrap.py`（几何、attach、采纳、固定参数）。
radixshmem 侧接口见 radixshmem 仓库的 `README.md` 与 `docs/api.md`，`radix-server --help` 列出全部参数。

## 1. 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `FLEXKV_ENABLE_RADIXSHMEM` | `0` | `1` 启用。在 `flexkv` 首次 import 前设置。 |
| `FLEXKV_RADIXSHMEM_SERVER_NAME` | `/flexkv` | attach 的 `radix-server --name`，即索引 shm 名，以 `/` 开头。gRPC 端点是 radixshmem 由名字派生的 `unix:///dev/shm/<name>.sock`。 |
| `FLEXKV_CPU_LAYOUT` | `BLOCKFIRST` | 必须是 `BLOCKFIRST`（默认即是）：一个 SlotStore slot 就是一个连续的 CPU block。 |
| `FLEXKV_INSTANCE_NUM` / `FLEXKV_INSTANCE_ID` | `1` / `0` | 同一节点上多个推理引擎共享一个 radix-server 时区分实例（第 4.5 节）。 |

`enable_remote`、`enable_p2p_cpu`、`enable_p2p_ssd` 必须关闭；每个副本（一组 TP/PP rank）须在一个节点内（或用 node-local DP），跨节点的副本只有主节点的 radix-server 登记它的 block，对端拉取也只落到主节点。两者都由 KVManager 构造时校验。SSD 层（`ssd_cache_gb > 0`）需要每节点再起一个只做索引的 radix-server 并设置 `FLEXKV_RADIXSHMEM_SSD_SERVER_NAME`，跨节点共享 SSD、PD 部署见 [cpu_ssd_pool_pd_zh.md](cpu_ssd_pool_pd_zh.md)。
跨节点复用由 radix-server 完成（etcd + RDMA），server 以集群参数启动时自动开启。

进程模型与 FlexKV 其它模式一致：`dp_size=1` 且单实例时 KVTaskEngine 在引擎进程内，TE 是它的子进程；
`dp_size>1` 或多实例时每节点一个 KVServer，DP 进程是它的 client，KVServer 里的 KVTaskEngine 和 TE attach radix-server。

## 2. 固定参数

attach 的其余参数是 `flexkv/server/shm_radix_bootstrap.py` 里的常量：

| 常量 | 值 | 含义 |
|---|---|---|
| `READY_TIMEOUT_S` | 600 | 等 server 可达且 ready 的总时长，覆盖 server 晚起、SlotStore prefault、集群 rendezvous；server 的 `--bootstrap-timeout` 不要超过它。 |
| `PREFETCH_TIMEOUT_MS` | 5000 | 一次 prefetch 拉取的服务端超时，到期后 job 以本地命中的部分完成。 |
| `PREFETCH_MAX_INFLIGHT` | 128 | 每个 KVTaskEngine 在飞的 peer 拉取上限，达到后新的 prefetch 跳过 peer 查询。 |
| `MAX_OUTSTANDING` | 256 | 一个 `RadixClient` 在飞的 peer 拉取 job 上限（job 完成即释放名额）。FlexKV 以 `block=False` 提交，达到上限时新 job 立即以本地命中完成。 |

## 3. 几何与 slot 数

FlexKV 交给 server 的几何（`shm_radix_bootstrap.expected_geometry` → `radixshmem.Geometry`）：

| 字段 | 来源 |
|---|---|
| `block_size` | `CacheConfig.tokens_per_block` |
| `full_slot_bytes` | 按 `StorageEngine` 的 BLOCKFIRST 布局算出的一个 CPU block 字节数 |
| `swa_slot_bytes` / `swa_window_blocks` | `CacheConfig.swa` 开启时一个 SWA page 的字节数与窗口块数；未开启则没有 SWA 池 |
| `slot_align` | 不超过 4096 且整除每个池 slot 字节数的最大二次幂，使 SlotStore stride 等于 block 字节数 |
| `register_chunk_tokens` | `0`，即 server 的 `--register-chunk-tokens`（默认 4096 token）；采纳后按 `tokens // tokens_per_block`（至少 1）换算成 block 数 |

server 的规划：`swa_slots = floor(swa_ratio × data_bytes / swa_stride)`，`full_slots = (data_bytes − SWA 占用) / full_stride`。
任一池为 0、模型有 SWA 而 `--swa-ratio` 为 0，configure 时拒绝，FlexKV 报 `cannot serve FlexKV's geometry`。

**采纳**（`adopt_geometry`，幂等）：`pools.full.num_slots` 写进 `CacheConfig.num_cpu_blocks`，`pools.swa.num_slots`
写进 `CacheConfig.swa.num_slots`，并在日志里给出 `register_chunk_tokens` 及其块数（`CacheEngineRadixShmem` 从 server 发布的
几何里读取它）。KVManager 与 KVTaskEngine 经 `adopt_radix_server` 各采纳一次，它同时把 server 的 cluster rank 写进
`CacheConfig.distributed_node_id`；TE 在 `recompute_cache_block_counts` 之后再采纳一次（该重算按 `cpu_cache_gb` 定容，
会覆盖先前的采纳）。
日志形如 `adopted radix-server /flexkv's geometry: FULL 8605 slots ..., SWA 1024 slots ...; RHT registration chunk 4096 tokens = 64 blocks`。

**校验**（`check_geometry`，TE 等 attach 方）：server 发布的 `block_size`、各池 `slot_bytes`、SlotStore stride、SWA 窗口
须与自身布局一致，否则报错退出。slot 数是 server 的，不在校验范围。

同一 server 上的多个 client 须带相同的几何（相同模型、page size、SWA 配置）；不同的几何被 server 以 `GeometryMismatch`
拒绝，FlexKV 报 `already serves another geometry`。

## 4. 启动

### 4.1 安装

radixshmem 的安装与传输后端（NIXL / Mooncake）构建见 radixshmem 仓库 `README.md`：

```bash
cd radixshmem && pip install -e .
```

每个节点运行一个 `radix-server`，它管理 `--data-bytes` 字节的主机内存，slot 大小由 FlexKV 交给它的几何决定。
`--name` 须显式给出：`radix-server` 的默认名是 `/radixshmem`，而 FlexKV 默认 attach `/flexkv`。

### 4.2 单机

```bash
# 运维，每节点一次；nohup / systemd 皆可。有 SWA 池的模型（DSv4 等）加 --swa-ratio，如 --swa-ratio 0.2。
radix-server --name /flexkv --data-bytes 1024G

# 推理引擎侧
export FLEXKV_ENABLE_RADIXSHMEM=1
export FLEXKV_CPU_LAYOUT=BLOCKFIRST
# 不设 FLEXKV_RADIXSHMEM_SERVER_NAME 即 attach /flexkv
```

server 起来后打印 `Waiting for a client's geometry`；FlexKV 的第一个进程 attach 时交出几何，server 建区域后 ready。
server 可晚于引擎启动，FlexKV 在 `READY_TIMEOUT_S`（600 s）内重试连接。

### SSD 索引持久化

保留每个节点的 CPU 服务，另启一个 SSD 索引服务。`--persist-dir` 保存索引快照，KV 数据仍存放在 `ssd_cache_dir`。

```bash
# 推理引擎环境
export FLEXKV_RADIXSHMEM_SSD_SERVER_NAME=/flexkv_ssd

# 独立进程，省略 --data-bytes
radix-server --name /flexkv_ssd --persist-dir /mnt/ssd/index
```

在 FlexKV 配置中固定 `ssd_cache_dir`，关闭 SSD 压缩，并确保 `ssd_cache_gb > cpu_cache_gb > 0`。
同一节点的服务和客户端须共享 `/dev/shm` 和 SSD 路径。

**进程重启后**，FlexKV 自动恢复本地快照中与 SSD 槽位元数据匹配的条目。保持模型权重、布局和块哈希不变。
**主机重启**或旧缓存缺少 `boot_id` 时，FlexKV 从空索引启动。

变更服务或重置缓存前，先暂停请求，等本地和跨机 I/O 以及对端排队的写入、索引插入和槽位回收全部完成。

- **首次启用、重启服务或调整布局前**，停止本节点所有 FlexKV 客户端。之后先启动服务，再启动客户端。请勿单独替换数据或元数据文件。
- **更换权重前**，在每个节点执行 `reset_cache()`。若失败，保持请求暂停，重试至所有节点成功。即使权重形状相同，也要换用新的 `ssd_cache_dir`。

#### 两节点 SSD 索引集群

按[部署指南第 4 节](cpu_ssd_pool_pd_zh.md#4-部署)配置集群，仅给各节点的 SSD 服务加 `--persist-dir`。两端使用相同的权重、布局和哈希方案，各自恢复本地索引。

- 默认共享文件后端只支持跨机读。确保两端能访问对方的 SSD 文件，保留 `FLEXKV_SSD_WRITE_MODE=local`。
- `global_dedup` 需要支持 `write_bound` 的后端。使用 NIXL 时，两端写入协议版本须一致。等两端索引和所有 NIXL 端点就绪后再接收请求。

### 4.3 多机（一个集群）

4 个节点，经 etcd 协调；除 `--rpc-address` 外每个节点命令相同。`--index-dev` 与 `--transfer-dev` 分别选控制面与数据面的网卡：

```bash
radix-server --name /flexkv --data-bytes 1024G --swa-ratio 0.2 \
    --expected-min-nodes 4 --registry etcd://10.0.0.1:2379 \
    --rpc-address 10.0.0.10 --index-dev mlx5_bond_0 \
    --transfer-dev mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
```

- 传输后端用 `--transfer-backend mooncake`（默认）或 `--transfer-backend nixl`；NIXL 不能自选端口，须同时给
  `--transfer-port`（如 `17000`）。已编入的后端：`python -c "import radixshmem; print(radixshmem._data.TRANSFER_BACKENDS)"`。
- `--rpc-address` 是对端拨入的 IP，也可用 `--rpc-interface <nic>` 从网卡解析；`--node-name` 空时为 `node<ip>`。
  同一 etcd 上跑多个集群时用不同的 `--cluster-id`（默认 `default`）。
- 调大 `--bootstrap-timeout`（默认 60 s）时保持小于 FlexKV 的 `READY_TIMEOUT_S`（600 s）。

集群一致的几何字段（`block_size`、池集合、每池 `slot_bytes`、SWA 窗口、`slot_align`、`register_chunk_tokens`）：每个节点
配置时把自己的这部分发布到 etcd `radix/<cluster_id>/geometry/<node>`，并与已发布的比对，不一致则拒绝；尚在等待几何的节点
采纳其中一条，因此只需一个节点的 FlexKV 交出几何。各节点的 slot 数（`--data-bytes`、`--swa-ratio`）可以不同。FlexKV 侧
每个节点同一个 `FLEXKV_RADIXSHMEM_SERVER_NAME`。

### 4.4 同机多节点（测试）

两个 server 在一台机器上：不同的 `--name`、不同的 `--node-name`、`--rpc-address 127.0.0.1`。两个 FlexKV 进程各自的
`FLEXKV_RADIXSHMEM_SERVER_NAME` 指向自己的 server，并各给一个 `FLEXKV_SERVER_RECV_PORT`。

### 4.5 一节点多引擎共享一个 server

两个独立的推理引擎（各自的 FlexKV、各自的 GPU）attach 同一个 radix-server，互相命中对方存的 KV：

```bash
# 引擎 A                                      # 引擎 B
FLEXKV_INSTANCE_NUM=2 FLEXKV_INSTANCE_ID=0    FLEXKV_INSTANCE_NUM=2 FLEXKV_INSTANCE_ID=1
```

同一个 `FLEXKV_RADIXSHMEM_SERVER_NAME`。`instance_num > 1` 走 server-client 模式：`instance 0` 的 dp0 内嵌本节点的 KVServer（或用
`FLEXKV_SERVER_LAUNCH_MODE=external` 单独启动），它的 TE 等 `instance_num × gpus_per_node` 张 GPU 都注册后 ready，
所以两个引擎都要启动。两边模型 / page size / SWA 配置必须相同（第 3 节）。node-local DP（多机 DP attention）下不支持多实例，
代码不拦截该组合，需由部署保证。

## 5. 命名

| 对象 | 名字 |
|---|---|
| index shm | `--name`；集群模式下 radixshmem 追加 `_<node_name>`，attach 方只需 `--name` |
| SlotStore shm | `<name>_data`（`--data-name` 可改） |
| gRPC socket | `/dev/shm/<name>.sock`，FlexKV 按名字派生；server 端保持默认 `--endpoint` |
| etcd 键空间 | `radix/<cluster_id>/...` |

## 6. 报错含义

- `FLEXKV_RADIXSHMEM_SERVER_NAME` 须以 `/` 开头且无空白。
- KVManager 构造时：打开了 `enable_remote`、`enable_p2p_cpu` 或 `enable_p2p_ssd`；一个副本跨节点。
- 计算几何时（attach 前）：`FLEXKV_CPU_LAYOUT != BLOCKFIRST`；SWA 开启但 `window_blocks < 1`。
- attach：
  - 600 s 内连不上 server 报 `no radix-server named ... reachable ...`（附启动命令）；
  - server 有响应但 attach 失败（如 `server is closed`）立即报错；
  - server 接受几何后建区域或加入集群失败，立即报 `failed to configure: ...`（附 server 的 `last_error`）；
    预算放不下 slot 等规划错误在交几何时即报 `cannot serve FlexKV's geometry`（第 3 节）；
  - 600 s 内 server 仍在等几何或仍在配置报 `not ready within ...`（附 server 当时的 `mode`）；
  - 集群模式下 CacheEngine 与 TE attach 索引时，连不上对端 RHT shard 会每 5 s 重试，到期报 `attaching the index failed`；
  - 几何冲突见第 3 节。
