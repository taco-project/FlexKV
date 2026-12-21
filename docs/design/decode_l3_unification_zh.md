# GLM-5.3 Flash Decode L3

D 通过 FlexKV 原生 Reader/Writer 读写 P 已注册的对象。FULL 是一整页主模型 KV 和对应 Index-K，STATE 是该页边界上的 KDA 加最多 8 页 DFlash2 draft。两次收益分开：D 拉 FULL 只减少这次 P→D 的传输；D 写 FULL 和 STATE 才可能让下一次 P 少算。

`SGLANG_FLEXKV_DECODE_L3_V2` 只决定 SGLang 走哪套接口，默认关闭。未设或为 `0` 时配套旧 FlexKV 包。设为 `1` 时 P、D 和 bootstrap 必须成套启用 V2，使用支持 PP 注册布局导出和原生绑定的包，不读布局文件，不导入旧包符号，失败时也不换接口。拉取和写入由 `SGLANG_FLEXKV_DECODE_L3_PULL` / `SGLANG_FLEXKV_DECODE_L3_WRITE` 控制，可以只开一边。

当前范围是单机 PP4 / 有效 TP2 的 P，以及 PP1、每个请求一个 attention owner 的 D。页长 256，draft 窗口 8 页。不满足就拒绝，不按位置兜底。

## P 导出

P 仍用 `_configure_mamba_registration()` 注册，不改页长、对象大小和搬运。末 stage 留下主模型和 draft 的权重摘要，连同各组的类型、行形状、Index-K 编码、Conv 分组和 draft 窗口，经原有 PP 汇总分发。

`registered_mamba_layout()` 按 stage 取 `group_region()`，导出 FULL 和 STATE 的有序组：全局层号、格式、起点、行宽、rank 跨度和 draft 序号。SGLang 把它放进现有的 `/route` 字段，附带页长、两种对象大小、身份、命名空间和 `mooncake_store_layout_version`。

SGLang 将解析后的生效配置传给联合缓存计划。计划指纹还包含实际 Ring 格式和主池 Index-K 编码（池化倍率、压缩、头维度、量化块大小），不包含容量或指针。联合缓存的命名空间因此换代，旧键不再命中；DSV4.1 的键不变。

## 权重身份

P 使用注册结果里的两份摘要，D 用 `draft_cache_identity()` 取本地摘要。两端对摘要和必须一致的生效配置做 SHA-256，得到已有握手字段 `auto-v1:<64位>`。路径、rank 和并行度不进入这个哈希。摘要缺失不判为相同。身份明确冲突时中止该请求；布局缺失且没有冲突时，跳过 L3，走普通 PD。

## D 绑定

每次接收均核对 peer 证明和身份。首次兼容布局触发后台初始化；Reader 用只读客户端，不等写就绪。调度线程只安装已就绪的组件，未就绪或超时的路径走普通 PD，不回改已承诺的传输范围。初始化超时或关闭后不重复注册，迟到的实例由创建者回收。已绑定实例不切换布局，仅 capability 字符串相同不足以启用读写。

FULL 用 `standard_target_groups()` 和 `build_transfer_entry_pairs()` 把 D 的主 KV、Index-K 排成 P 的组顺序，并对照 PD 注册的地址和长度。跳过的 Index-K 层对应 PD 中的空占位。Reader 和 Writer 共用这一份 FULL。

STATE 只在写入打开时绑定。KDA 用已有的分片函数，从 D 的完整槽切到 P 的 TP2：Conv 的 Q、K、V 各自切，Temporal 按 head 切。draft 绑定一套物理 K/V，运行时按窗口序号选页。`PageLayout.from_segments()` 要求源段不越行，目标无空洞、重叠或越界，末端等于 P 的 `snapshot_bytes`。STATE 不兼容时，已核对的 FULL 读取仍可用。

## 读

调度器决定驻留范围、候选页和承诺前缀。适配器调用原生 Reader 的 `submit_prefetch`、`ready_end`、`allocation_fence` 和 `commit_h2d`。提交给 CE 的页号转成 Python 整数；PD 发出的 `int32` 数组不变。`ready_end` 的等待预算为 0。

`finish()` 若在退役前失败，适配器先 `cancel_and_poll_quiescent(gpu_only=True)` 再抛出原异常。调度循环调用 `poll_local_resources()`，迟到的 GET 没有新请求也能回收。成本模型、分波、Pod 槽等待和 FULL scatter 未改。D 不从 L3 读 STATE。

## 写

DSV 仍从 peer 选择 FULL-only 或 FULL + SWA。GLM 用 `from_binding` 绑定 FULL、STATE、命名空间和布局版本，尾对象类型是 `PoolKind.MAMBA`，不回填 prompt。两条路径共用暂存、预热、拆批、CUDA 事件和后台 PUT。

GLM 生成中只写新增完整 FULL 页，预算或背压延期后从已提交位置续补。`SGLANG_FLEXKV_DECODE_L3_WRITE_PAGES_PER_STEP` 默认 8，限制每个 Writer 每步可延期的 FULL 总页数，0 不限；结束请求豁免。这不是总字节上限。`SGLANG_FLEXKV_DECODE_L3_WRITE_GPU_STAGING_SLOTS` 默认 2，夹到 1 至 `SGLANG_FLEXKV_DECODE_L3_WRITE_SLOTS`（Host 默认 16）之间。GPU 槽等 D2H，Host 槽等发布完成。

联合快照的 `end` 必须页对齐，且不超过该请求可见 KV。不能把同一份快照截短后挂到更早的页。源是一个 KDA 槽和已经存在的 draft 页；不足 8 页时末尾补 0，缺失、重复、零页或越界则跳过。整页边界上的 L3 快照最多 8 页 draft。PD 当前窗口在非整页结尾仍可能跨 9 页，那一段不写入 L3。

正常结束时只在超过 prompt 的最后一个可见完整页收尾，最多一份 STATE。结束步刚跨页时核对 verify 的实际位置，页内结束时按精确跟踪长度取回保留槽；检查在途覆盖和 Ring 有效范围。不能证明安全时只写合法 FULL。若 FULL 已采集齐，则只采集 STATE，不重读末页。共享 gather 对 STATE 使用 `[N, 9]` 的索引和每份快照一个有效位，FULL 和 SWA 仍用一维行号。

SGLang 复用调度器已经算出的边界、Mamba 槽和 draft 页，并检查会话、LoRA、嵌入和 scope 没有变化。`checkpoint_batch()` 返回前调用 `finish_step()`，源槽释放前读取已经排进流。外层再调用一次会直接返回。

## 键、发布和关闭

读和写都使用 P 公布的布局版本。FULL 的类型是 `PoolKind.KV`，联合 STATE 是 `PoolKind.MAMBA`。请求作用域由 SGLang 编好，FlexKV 只再拼一次模型命名空间。DSV 保持原编码，尾对象仍是 `PoolKind.SWA`。

FIFO 工作线程先确认同一前缀新增的 FULL，再 PUT 尾对象。STATE-only 使用已确认末页的原始前缀哈希，不重复推进哈希。即使跨批，前序 FULL 失败或确认边界不符也不发对应 STATE。STATE 失败不撤销已成功的 FULL。下一次 P 只在实际连续的 FULL 前缀内选最后一个有效快照，中间分叉不保证有快照。

进程退出时分别关闭原生 Reader 和 Writer，一边报错也要关另一边。单请求在本地 H2D 排空、并且拿到所需远端 ACK 之后才回收 GPU 页。

## 没有改的部分

Router、PD 数据协议、P 的恢复算法、成本公式、Pod 槽等待、FULL scatter 和 DSV 文件名都未改。FlexKV 不解析旧的 `GLM53DecodeL3Layout`，也不与旧 GLM 包的键或对象兼容。
