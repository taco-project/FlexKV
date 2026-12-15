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

每个节点保留上面的 CPU 服务，另启一个 SSD 索引服务。给推理引擎配置固定的 `ssd_cache_dir` 和正数 `ssd_cache_gb`。同一节点的服务和客户端共享 `/dev/shm` 和 SSD 路径。单机启动示例如下。

```bash
# 在推理引擎环境设置
export FLEXKV_RADIXSHMEM_SSD_SERVER_NAME=/flexkv_ssd

# 在单独进程启动 SSD 索引服务
radix-server --name /flexkv_ssd --persist-dir /mnt/ssd/index
```

FlexKV 在首次 Configure 前读取服务的持久化设置。它在第一个 SSD 目录维护 `flexkv_rsm_ssd.json`、相邻的 `.meta` 和用于串行化文件初始化的 `.lock`。每次写之前先将目标 slot 的 meta 置零，等所有 FULL 层和 SWA 页写成功后，发布前缀块 hash，再插入索引。关闭持久化后，已经启用过的文件仍按这个顺序写。再次启用时，只恢复 checkpoint 与 meta 匹配的条目。没有 checkpoint 且从未启用过的目录沿用原来的流程。

- 重启 CPU 或 SSD 索引服务时，先停止本节点上使用它的 FlexKV 进程，再启动服务和客户端。FlexKV 启动时会触发 SSD 索引恢复。运行中的 FlexKV 检测到共享内存被删除或替换后，会将 GET 视为未命中并跳过 PUT，直到 FlexKV 重启。
- SSD Worker 在启动时获取共享的 `WriterLock`，退出时等 I/O 结束后释放。索引恢复会等待所有旧 Worker 释放锁，包括空闲的 Worker。文件重建发生在 Configure 之前，修改布局或重建文件前必须先停掉所有使用者并排空 I/O。
- 换权重前，暂停所有客户端的请求并排空本地和跨机 I/O，在各节点执行 `reset_cache()`。只要目录已启用过持久化，FlexKV 就会先调用 `SlotMetaWriter.invalidate_all()` 原地清零所有池的 meta，再清空索引。即使暂时关闭 checkpoint，旧快照也无法恢复这些条目。请同步升级 radixshmem 扩展。
- 如果仍有 NIXL 写入，重置会报忙。清零失败时，部分 meta 可能已经清零。请保持请求暂停，排查后重试，等所有节点成功后再恢复服务。单独调用 `RadixClient.reset()` 只会清空索引。
- `storage_id` 标识一组 SSD 文件及其布局，`index_id` 标识一次索引实例和重置代数。禁止在外部原地改写数据或单独替换 meta。
- 一个 SSD 目录只供同一版权重使用。同形状换权重时使用新目录。保留 `FLEXKV_HASH_SCHEME` 原有含义，外部传入的块 hash 必须跨重启稳定。
- 第一次启用前先停掉所有旧客户端并排空写入。SSD 读写沿用 `FLEXKV_IOURING_ENTRIES` 和 `FLEXKV_IOURING_FLAGS`。如果写 worker 被强杀，文件锁释放后内核仍可能完成已提交的 io_uring 写。复用同一存储前需确认旧 I/O 已结束。
- 持久化要求 SSD 数据无压缩。同一次系统启动期间，进程重启可以恢复缓存。FlexKV 在 `flexkv_rsm_ssd.json` 中记录 Linux 的 `boot_id`。机器重启后（包括正常重启），或首次升级遇到缺少 `boot_id` 的旧文件时，FlexKV 会更换 `storage_id`、重建 meta 并从空索引开始，避免旧 hash 指向已被覆盖的数据。若无法从 `/proc/sys/kernel/random/boot_id` 读取有效值，FlexKV 会停止初始化该缓存。

#### 两节点 SSD 索引集群

每个节点独立保存 SSD 数据、Slot Meta 和 checkpoint，恢复本地索引后重新注册路由。各节点的 checkpoint 不构成全局快照。两端使用相同的模型、布局和哈希方案，SSD 的 `--cluster-id` 与 CPU 集群分开。

在两台机器上分别用以下命令启动 SSD 索引服务，省略 `--data-bytes`。假设 etcd 和 Redis Cluster 已就绪。节点 B 将 `nodeA` 和 `10.0.0.11` 换成 `nodeB` 和 `10.0.0.12`。

```bash
export RADIXSHMEM_REDIS_ADDRS=10.0.0.1:7001,10.0.0.1:7002,10.0.0.1:7003
radix-server --name /flexkv_ssd --persist-dir /mnt/ssd/index \
    --expected-min-nodes 2 --registry etcd://10.0.0.1:2379 --cluster-id kv_ssd \
    --node-name nodeA --rpc-address 10.0.0.11 --rpc-port 24611
```

两端推理引擎统一使用 NIXL，共享端点目录。将 IP 改为对端能访问的本机地址。

```bash
export FLEXKV_RADIXSHMEM_SSD_SERVER_NAME=/flexkv_ssd
export FLEXKV_PEER_SSD_MANIFEST_DIR=/shared/flexkv-manifests
export FLEXKV_REMOTE_SSD_READER=flexkv.transfer.workers.peer_ssd_nixl:make_reader
export FLEXKV_NIXL_SSD_IP=10.0.0.11
export FLEXKV_SSD_WRITE_MODE=global_dedup
```

启动两端 FlexKV，由各自的客户端提交 SSD 布局。等两个索引都进入 READY 且各池 NIXL 端点就绪后再接收请求。重启前停止向相关节点发起新请求，排空本地和跨机 I/O。

持久化模式下，`global_dedup` 要求传输后端支持 `write_bound`，由目标节点校验索引并更新 Slot Meta。默认共享文件后端只支持跨机读，要求两端能访问对方的 SSD 文件，并保留 `FLEXKV_SSD_WRITE_MODE=local`。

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
