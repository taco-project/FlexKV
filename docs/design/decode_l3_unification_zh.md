# GLM-5.3 Flash Decode L3

D 读写的是 P 已经在 FlexKV A 里注册的对象。FULL 是一整页主模型 KV 和对应 Index-K，STATE 是该页边界上的 KDA 加最多 8 页 DFlash2 draft。两次收益分开：D 拉 FULL 只减少这次 P→D 的传输；D 写 FULL 和 STATE 才可能让下一次 P 少算。

`SGLANG_FLEXKV_DECODE_L3_V2` 只决定 SGLang 走哪套接口，默认关闭。关闭时用布局文件和旧 FlexKV 包。打开时 P、D 和 bootstrap 都使用从 A 的 `34aa4715` 拉出的包，不读布局文件，不导入旧包符号，失败时也不换接口。拉取和写入仍由原来的 `SGLANG_FLEXKV_DECODE_L3_PULL` / `WRITE` 控制，可以只开一边。

当前范围是单机 PP4 / 有效 TP2 的 P，以及 PP1、每个请求一个 attention owner 的 D。页长 256，draft 窗口 8 页。不满足就拒绝，不按位置兜底。

## P 导出

P 仍用 `_configure_mamba_registration()` 注册，不改页长、对象大小和搬运。末 stage 留下主模型和 draft 的权重摘要，连同各组的类型、行形状、Index-K 编码、Conv 分组和 draft 窗口，经原有 PP 汇总分发。

`registered_mamba_layout()` 按 stage 取 `group_region()`，导出 FULL 和 STATE 的有序组：全局层号、格式、起点、行宽、rank 跨度和 draft 序号。SGLang 把它放进现有的 `/route` 字段，附带页长、两种对象大小、身份、命名空间和 `mooncake_store_layout_version`。

有 PP draft 且存在窗口时，计划指纹纳入归一化后的生效配置。因此这份包的 PP draft 命名空间相对 `34aa4715` 会换代，旧对象不会命中。

## 权重身份

P 使用注册结果里的两份摘要，D 用 `draft_cache_identity()` 取本地摘要。两端对摘要和必须一致的生效配置做 SHA-256，得到已有握手字段 `auto-v1:<64位>`。路径、rank 和并行度不进入这个哈希。摘要缺失不判为相同。身份明确冲突时中止该请求；布局缺失且没有冲突时，跳过 L3，走普通 PD。

`_shard_digest()` 先打开权重文件，对这个 fd 做 `fstat` 再采样，读完核对 fd 未变且路径仍指向同一个 inode。摘要算法不变。读取过程中被修改或替换仍拒绝。打开前的路径时间戳可能滞后，不能再以打开前的 `stat` 当作读取期间文件被换掉。

## D 绑定

第一个同时带有身份、布局和 capability 的 peer 绑定一次。之后的请求只核对这三项，不替换已绑定的实例，也不因为 capability 字符串相同就启用读写。

FULL 用 `standard_target_groups()` 和 `build_transfer_entry_pairs()` 把 D 的主 KV、Index-K 排成 P 的组顺序，并对照 PD 注册的地址和长度。跳过的 Index-K 层对应 PD 中的空占位。Reader 和 Writer 共用这一份 FULL。

STATE 只在写入打开时绑定。KDA 用已有的分片函数，从 D 的完整槽切到 P 的 TP2：Conv 的 Q、K、V 各自切，Temporal 按 head 切。draft 绑定一套物理 K/V，运行时按窗口序号选页。`PageLayout.from_segments()` 要求源段不越行，目标无空洞、重叠或越界，末端等于 P 的 `snapshot_bytes`。STATE 不兼容时，已核对的 FULL 读取仍可用。

## 读

调度器决定驻留范围、候选页和承诺前缀。适配器调用 A 的 `submit_prefetch`、`ready_end`、`allocation_fence` 和 `commit_h2d`。提交给 CE 的页号转成 Python 整数；PD 发出的 `int32` 数组不变。`ready_end` 的等待预算为 0。

`finish()` 若在退役前失败，适配器先 `cancel_and_poll_quiescent(gpu_only=True)` 再抛出原异常。调度循环调用 `poll_local_resources()`，迟到的 GET 没有新请求也能回收。成本模型、分波、Pod 槽等待和 FULL scatter 未改。D 不从 L3 读 STATE。

## 写

DSV 仍从 peer 选择 FULL-only 或 FULL + SWA。GLM 传入已绑定的 FULL、STATE、命名空间、布局版本、槽数和页预算；尾对象类型是 `PoolKind.MAMBA`，不回填 prompt。两条路径共用暂存、预热、拆批、CUDA 事件和后台 PUT。GLM 的 GPU 暂存槽数是 `min(slots, 2)`。

联合快照的 `end` 必须页对齐，且不超过该请求可见 KV。不能把同一份快照截短后挂到更早的页。源是一个 KDA 槽和已经存在的 draft 页；不足 8 页时末尾补 0，缺失、重复、零页或越界则跳过。整页边界上的 L3 快照最多 8 页 draft。PD 当前窗口在非整页结尾仍可能跨 9 页，那一段不写入 L3。

共享 gather 对 STATE 使用列号和源行跨度，索引形状是 `[N, 9]`，每份快照一个有效位。FULL 和 SWA 仍用一维行号。带尾对象的请求继续不受 `pages_per_step` 限制。

SGLang 复用调度器已经算出的边界、Mamba 槽和 draft 页，并检查会话、LoRA、嵌入和 scope 没有变化。`checkpoint_batch()` 返回前调用 `finish_step()`，源槽释放前读取已经排进流。外层再调用一次会直接返回。

## 键、发布和关闭

读和写都使用 P 公布的布局版本。FULL 的类型是 `PoolKind.KV`，联合 STATE 是 `PoolKind.MAMBA`。请求作用域由 SGLang 编好，FlexKV 只再拼一次模型命名空间。DSV 保持原编码，尾对象仍是 `PoolKind.SWA`。

先确认回执里的 FULL，再 PUT 尾对象。同一回执中 FULL 没有全部确认时，不发布这份 STATE。下一次 P 能否恢复，仍由它自己的连续前缀查询决定。

进程退出时分别关闭原生 Reader 和 Writer，一边报错也要关另一边。单请求在本地 H2D 排空、并且拿到所需远端 ACK 之后才回收 GPU 页。

## 没有改的部分

Router、PD 数据协议、P 的恢复算法、成本公式、Pod 槽等待、FULL scatter 和 DSV 文件名都未改。FlexKV 不解析旧的 `GLM53DecodeL3Layout`，也不与旧 GLM 包的键或对象兼容。

本分支从 `34aa4715` 拉出。`taco-FlexKV-master_nvidia` 上其后的 `bd94f0fc` 和 `ceeda85e` 是另一套实现；合入时替换那两笔，不要叠在同一套 Writer 上。
