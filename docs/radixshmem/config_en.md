# Radixshmem mode configuration

[中文文档](config_zh.md)

FlexKV can use radixshmem for its CPU tier: the index, SlotStore and cross-node
pulls. Configuration is split between the operator, who starts one `radix-server`
per node with the storage budget and cluster settings, and FlexKV, which enables
and attaches to the server.

The first FlexKV client sends block and SWA geometry to the server. The server
plans slot counts from `--data-bytes` and `--swa-ratio`; every FlexKV process
adopts those counts as `num_cpu_blocks` and, when enabled, `swa.num_slots`.
`cpu_cache_gb` does not size this tier. An explicitly configured CPU size is
reported as a warning; otherwise the notice is informational. FlexKV does not
start or size the server. See `flexkv/server/shm_radix_bootstrap.py` and the
radixshmem repository's README, API documentation and `radix-server --help`.

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `FLEXKV_ENABLE_RADIXSHMEM` | `0` | Set to `1` before the first FlexKV import to enable this mode. |
| `FLEXKV_RADIXSHMEM_SERVER_NAME` | `/flexkv` | Server's `--name`; a shared-memory name starting with `/`. The gRPC endpoint is derived from that name. |
| `FLEXKV_CPU_LAYOUT` | `BLOCKFIRST` | Must be `BLOCKFIRST`: one SlotStore slot is one contiguous CPU block. |
| `FLEXKV_INSTANCE_NUM` / `FLEXKV_INSTANCE_ID` | `1` / `0` | Identify engines sharing a server on one node. |

The SSD tier needs a separate index-only server. Disable `enable_remote`,
`enable_p2p_cpu` and `enable_p2p_ssd`, and keep each replica (a set of TP/PP
ranks) on one node or use node-local DP: for a replica spanning nodes only the
master node's radix-server indexes a block, and a peer pull lands there alone.
`KVManager` checks these combinations.
Cross-node reuse is handled by a clustered radix-server (etcd and RDMA).
For one DP and one instance, KVTaskEngine runs in the engine process and TE is
its child. Multiple DP clients or instances use a per-node KVServer whose
KVTaskEngine and TE attach to radix-server.

## Fixed parameters

The following are constants in `flexkv/server/shm_radix_bootstrap.py`:

| Constant | Value | Meaning |
| --- | --- | --- |
| `READY_TIMEOUT_S` | 600 | Total wait for server reachability and readiness, including late startup, prefault and cluster rendezvous. Keep the server's bootstrap timeout below this. |
| `PREFETCH_TIMEOUT_MS` | 5000 | Server-side timeout for one peer pull; the job completes with the local hits available at expiry. |
| `PREFETCH_MAX_INFLIGHT` | 128 | Maximum peer pulls in flight per KVTaskEngine; new prefetches skip peer lookup at the limit. |
| `MAX_OUTSTANDING` | 256 | Maximum outstanding peer-pull jobs per `RadixClient`. FlexKV submits nonblocking; at the limit the new job completes with local hits. |

## Geometry and slot counts

FlexKV sends `block_size` from `CacheConfig.tokens_per_block`, `full_slot_bytes`
from the BLOCKFIRST CPU block layout, and, when SWA is enabled, `swa_slot_bytes`
and `swa_window_blocks`. `slot_align` is the largest power of two no greater
than 4096 that divides every slot size, so the SlotStore stride equals the block
size. `register_chunk_tokens=0` leaves the server's configured registration
chunk in effect; FlexKV converts its published value to blocks, with at least one
block.

The server plans SWA slots as `floor(swa_ratio * data_bytes / swa_stride)` and
uses the remaining budget for FULL slots. If a required pool would have zero
slots, or an SWA model uses a zero SWA ratio, configuration is rejected. Once
published, FlexKV adopts the slot counts and the cluster rank. KVManager and
KVTaskEngine adopt them, and TE adopts them again after its block-count
recomputation so that the server's counts remain authoritative.

Attachers check block size, pool slot bytes and stride, and SWA window against
their own layout. Slot counts themselves come from the server. Clients sharing
a server must supply compatible geometry; a mismatch is rejected. In a cluster,
nodes must agree on geometry, but may have different byte budgets and slot counts.

## Startup

### Install

Follow the radixshmem repository for installation and building Mooncake or NIXL
backends. For an editable Python installation:

```bash
cd radixshmem && pip install -e .
```

Start one `radix-server` on each node. Supply `--name` explicitly: radix-server's
default name is `/radixshmem`, whereas FlexKV attaches to `/flexkv` by default.

### Single node

```bash
# Operator, once per node. For a model with SWA, add e.g. --swa-ratio 0.2.
radix-server --name /flexkv --data-bytes 1024G

# In the engine environment, before importing FlexKV:
export FLEXKV_ENABLE_RADIXSHMEM=1
export FLEXKV_CPU_LAYOUT=BLOCKFIRST
# Unset FLEXKV_RADIXSHMEM_SERVER_NAME to attach to /flexkv.
```

The server waits for a client's geometry and creates its regions before becoming
ready. It may start after the engine; FlexKV retries within `READY_TIMEOUT_S`.

### Persistent SSD index

Keep the CPU service above on each node. Set a stable `ssd_cache_dir` and a
positive `ssd_cache_gb` in the engine. Processes on the same node must share
the SSD paths and `/dev/shm` mount. For a single node, run the following.

```bash
export FLEXKV_RADIXSHMEM_SSD_SERVER_NAME=/flexkv_ssd

# Start the separate SSD index service in another process.
radix-server --name /flexkv_ssd --persist-dir /mnt/ssd/index
```

FlexKV reads the server setting before Configure and maintains
`flexkv_rsm_ssd.json` and its `.meta` file in the first SSD directory.
The adjacent `.lock` file serializes storage initialization.
FlexKV invalidates each destination before dispatch and publishes prefix hashes
only after every FULL layer and SWA page succeeds, before index insertion.
Once provisioned, the files follow this protocol even while checkpointing is
disabled. Re-enabling it restores only entries whose hashes still match.

- Stop the node's FlexKV clients before restarting their CPU or SSD index
  server, then start the clients again. FlexKV triggers SSD index recovery at
  startup. If a running client detects a removed or replaced shared memory
  segment, GETs miss and PUTs are skipped until that client restarts.
- SSD workers acquire a shared `WriterLock` at startup and release it at
  shutdown after I/O drains. Index recovery waits for all old workers to
  release this lock, including idle workers. File rebuilding happens before
  Configure, so stop all users and drain I/O before replacing files or
  changing layouts.
- Before changing weights, pause requests on all clients, drain local and peer
  I/O, and run `reset_cache()` on every node. For directories that have used
  persistence, FlexKV clears slot metadata in every pool in place before
  resetting the index. This prevents an old checkpoint from restoring those
  entries even if checkpointing is temporarily disabled. Upgrade the radixshmem
  extension to one that provides `SlotMetaWriter.invalidate_all()`.
- Reset reports busy if an incoming NIXL write is in progress. An I/O error
  can leave the metadata partially cleared. Keep requests paused, resolve the
  error and retry until all nodes succeed. Calling `RadixClient.reset()` alone
  clears only the index.
- `storage_id` identifies the files and layout. `index_id` identifies a server
  instance and reset generation. Never modify data in place or replace
  metadata separately.
- Dedicate the directory to one set of model weights. Use a fresh directory for
  new weights even if shapes match. `FLEXKV_HASH_SCHEME` keeps its existing
  meaning. Caller-supplied block hashes must remain stable across restarts.
- Stop legacy clients and drain writes before first use. SSD reads and writes
  retain `FLEXKV_IOURING_ENTRIES` and `FLEXKV_IOURING_FLAGS`. If a writer dies,
  submitted io_uring writes can outlive its file lock. Confirm that these
  operations have finished before reusing the same storage.
- Persistence requires uncompressed SSD data. Process restarts can recover the
  cache within the same Linux boot. FlexKV records the kernel `boot_id` in
  `flexkv_rsm_ssd.json`. After any host reboot, including a clean reboot, or
  when upgrading a marker without a boot ID, FlexKV assigns a new `storage_id`,
  rebuilds slot metadata, and starts with an empty index. This prevents stale
  hashes from matching overwritten data. Cache initialization fails if FlexKV
  cannot read a valid ID from `/proc/sys/kernel/random/boot_id`.

#### Two-node SSD index cluster

Each node keeps its own SSD data, slot metadata and checkpoints. It restores
its local index and registers its routes again. Checkpoints do not form a global
snapshot. Use the same model, layout and hash scheme on both nodes and a
separate `--cluster-id` for the SSD tier.

With etcd and Redis Cluster running, start an index-only SSD server on each
node. Omit `--data-bytes`. On node B, replace `nodeA` and `10.0.0.11` with
`nodeB` and `10.0.0.12`.

```bash
export RADIXSHMEM_REDIS_ADDRS=10.0.0.1:7001,10.0.0.1:7002,10.0.0.1:7003
radix-server --name /flexkv_ssd --persist-dir /mnt/ssd/index \
    --expected-min-nodes 2 --registry etcd://10.0.0.1:2379 --cluster-id kv_ssd \
    --node-name nodeA --rpc-address 10.0.0.11 --rpc-port 24611
```

Configure both engines to use NIXL and a shared endpoint directory. Set the
IP on each node to its own peer-reachable address.

```bash
export FLEXKV_RADIXSHMEM_SSD_SERVER_NAME=/flexkv_ssd
export FLEXKV_PEER_SSD_MANIFEST_DIR=/shared/flexkv-manifests
export FLEXKV_REMOTE_SSD_READER=flexkv.transfer.workers.peer_ssd_nixl:make_reader
export FLEXKV_NIXL_SSD_IP=10.0.0.11
export FLEXKV_SSD_WRITE_MODE=global_dedup
```

Start FlexKV on both nodes so each client supplies its local SSD layout.
Wait for both indexes to report READY and all NIXL pool endpoints to come up
before serving traffic. Before restarting a node, stop new requests to it and
drain local and peer I/O.

Persistent `global_dedup` requires a backend with `write_bound` so the target
can validate its index and update slot metadata. The default shared-file
reader supports only peer reads with persistence. Keep
`FLEXKV_SSD_WRITE_MODE=local` and make each node's SSD files visible to its peer
when using that reader.

### Multi-node cluster

For four nodes coordinated by etcd, run the following on each node with its own
`--rpc-address`. Choose appropriate control- and data-plane devices:

```bash
radix-server --name /flexkv --data-bytes 1024G --swa-ratio 0.2 \
    --expected-min-nodes 4 --registry etcd://10.0.0.1:2379 \
    --rpc-address 10.0.0.10 --index-dev mlx5_bond_0 \
    --transfer-dev mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
```

`--transfer-backend` selects Mooncake (default) or NIXL; NIXL also needs a
`--transfer-port`. Inspect compiled backends with
`python -c "import radixshmem; print(radixshmem._data.TRANSFER_BACKENDS)"`.
The peer-reachable address can instead be derived using `--rpc-interface`.
Use distinct `--cluster-id` values when multiple clusters share etcd. Keep an
increased `--bootstrap-timeout` below FlexKV's 600-second ready timeout. Cluster
nodes publish and compare geometry through etcd; a node waiting for geometry
may adopt one already published by another node.

### Two nodes on one machine for testing

Use different `--name` and `--node-name` values, `--rpc-address 127.0.0.1`,
a separate `FLEXKV_RADIXSHMEM_SERVER_NAME` for each FlexKV process, and distinct
`FLEXKV_SERVER_RECV_PORT` values.

### Multiple engines on one node

Engines sharing a radix-server must use the same server name and compatible
model, page size and SWA geometry. Set `FLEXKV_INSTANCE_NUM=2` for both, and
`FLEXKV_INSTANCE_ID=0` and `1` respectively. Multiple instances use
server-client mode; client 0 starts the embedded KVServer unless an external
server is used with `FLEXKV_SERVER_LAUNCH_MODE=external`. Its TE waits for the expected GPU registrations, so both engines
must start. Multi-instance with node-local DP (multi-node DP attention) is not
supported; deployment must avoid this combination.

## Names

| Object | Name |
| --- | --- |
| Index shared memory | `--name`; cluster mode adds `_<node_name>` internally, while clients use `--name`. |
| SlotStore shared memory | `<name>_data`, unless changed by `--data-name`. |
| gRPC socket | Derived from the name under `/dev/shm`; keep the server's default `--endpoint`. |
| etcd keys | `radix/<cluster_id>/...`. |

## Errors

The server name must start with `/` and contain no whitespace. KVManager rejects
remote and FlexKV P2P combinations and a replica spanning nodes. Geometry
construction rejects a non-BLOCKFIRST CPU layout and an enabled SWA window
smaller than one block.
Attach reports unreachable or not-ready servers after the 600-second budget;
server configuration failures and incompatible geometry are reported as errors.
In cluster mode index attachment retries unreachable RHT shards until the ready
budget expires. Check the server's `last_error` for bootstrap and sizing failures.
